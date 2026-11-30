"""Fixed-horizon action-conditioned cached prediction, never a planner/test reader."""

from pathlib import Path
import argparse
import json
import numpy as np
import torch
from scripts.data.loader import MeasurementReader
from scripts.data.file_io import sha256_file, write_json_new
from scripts.encoders.pose import (
    pose_targets,
    visibility_mask,
    group_scores,
    group_error_tensors,
)
from scripts.encoders.probes import load_probe
from scripts.df.data import model_tokens
from scripts.df.diffusion import sample_action_conditioned

HORIZONS = {1: 2, 2: 3, 4: 5, 8: 9}


@torch.no_grad()
def latent_prediction(
    model,
    schedule,
    dataset,
    *,
    indices: list[int],
    device: str,
    seed: int,
    stabilization_level: int,
    probe=None,
    batch_size: int = 64
) -> dict:
    if (
        dataset.identity.get("split", "validation") == "test"
        or not indices
        or batch_size < 1
    ):
        raise ValueError(
            "Prediction uses explicit nonempty validation windows, never test"
        )
    generator = torch.Generator().manual_seed(seed)
    predicted = {h: [] for h in HORIZONS}
    true = {h: [] for h in HORIZONS}
    states = {h: [] for h in HORIZONS}
    mode = model.training
    try:
        model.eval()
        reader = (
            MeasurementReader(dataset.prepared, purpose="evaluation")
            if probe is not None
            else None
        )
        for start in range(0, len(indices), batch_size):
            samples = [dataset[index] for index in indices[start : start + batch_size]]
            truth = torch.from_numpy(
                np.stack([model_tokens(sample) for sample in samples])
            ).to(device)
            output = sample_action_conditioned(
                model,
                schedule,
                truth,
                generator=generator,
                stabilization_level=stabilization_level,
            )
            for horizon, token in HORIZONS.items():
                predicted[horizon].append(output[:, token, 10:].cpu().numpy())
                true[horizon].append(truth[:, token, 10:].cpu().numpy())
            if reader is not None:
                for sample in samples:
                    metadata = sample["metadata"]
                    frames = [
                        metadata["frame_indices"][token] for token in HORIZONS.values()
                    ]
                    labels = reader.read(metadata["episode_id"], frames)
                    for index, horizon in enumerate(HORIZONS):
                        states[horizon].append(labels["state"][index])
    finally:
        model.train(mode)
    report = {
        "windows": len(indices),
        "samples_per_window": 1,
        "sampling_steps": schedule.sampling_steps,
        "seed": seed,
        "scope": "action-conditioned;real-first-two-tokens;autoregressive-generated-features",
        "horizons": {},
    }
    for horizon in HORIZONS:
        p = np.concatenate(predicted[horizon])
        t = np.concatenate(true[horizon])
        entry = {
            "feature_mse_within_arm_diagnostic": float(
                np.mean((p.astype(np.float64) - t) ** 2)
            )
        }
        if probe is not None:
            state = np.stack(states[horizon])
            targets = pose_targets(state)
            visible = visibility_mask(state, 15.0, "expanded_box")

            def scores(prediction):
                if visible.any():
                    return group_scores(
                        prediction, targets, probe.scaling.target_variance, visible
                    )
                position, angle, _ = group_error_tensors(
                    torch.from_numpy(prediction.astype(np.float64)),
                    torch.from_numpy(targets.astype(np.float64)),
                    torch.from_numpy(probe.scaling.target_variance),
                    torch.from_numpy(visible),
                )
                return {
                    "T_position": position.item(),
                    "T_angle": angle.item(),
                    "pusher_position": None,
                    "score": None,
                    "visible_rows": 0,
                    "rows": len(targets),
                }

            entry["predicted_pose"] = scores(probe.predict(p))
            entry["true_feature_probe_baseline"] = scores(probe.predict(t))
        report["horizons"][str(horizon)] = entry
    return report


def main() -> None:
    from contextlib import ExitStack
    import fcntl
    import os
    from scripts.encoders.checkpoints import load_checkpoint
    from scripts.encoders.runtime import require_single_gpu, model_time_limit
    from scripts.df.config import load_config
    from scripts.df.runtime import configure, gpu_ownership
    from scripts.df.artifacts import load_dataset
    from scripts.df.model import CausalTransformer
    from scripts.df.diffusion import DiffusionSchedule
    from scripts.df.runtime import verify_source

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--code-revision", required=True)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--smoke-one", action="store_true")
    scope.add_argument("--all-validation-windows", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    verify_source(args.code_revision)
    config = load_config(args.config)
    configure(config)
    with ExitStack() as stack:
        uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        stack.enter_context(gpu_ownership(uuid))
        require_single_gpu()
        directory = args.checkpoint.parent
        lock = stack.enter_context(
            (directory.parent / ("." + directory.name + ".df.lock")).open("ab")
        )
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = load_checkpoint(args.checkpoint)
        digest = sha256_file(args.checkpoint)
        ledger = json.loads((directory / "run_state.json").read_text())
        if (
            digest != ledger["last_checkpoint_sha256"]
            or state.get("kind") != "diffusion-forcing"
            or state["identity"] != ledger["identity"]
            or state["identity"]["recipe"] != config.digest()
            or state["identity"]["run"]["code_revision"] != args.code_revision
            or state["identity"]["run"]["assets_index_sha256"]
            != sha256_file(args.assets)
            or state["identity"]["run"]["run_id"] != args.run_id
            or state["completed_updates"] != state["attempted_updates"]
            or ledger["completed_updates"] != state["completed_updates"]
            or ledger["attempted_updates"] != state["completed_updates"]
        ):
            raise ValueError("DF prediction checkpoint/source/assets/ledger mismatch")
        if args.all_validation_windows and (
            state["checkpoint_role"] != "final"
            or state["completed_updates"] != config.max_updates
        ):
            raise ValueError("Full validation requires the final production checkpoint")
        dataset, run = load_dataset(
            args.assets, args.run_id, "validation", horizon=config.window - 1
        )
        probe_path = Path(run["probe"]["path"])
        if sha256_file(probe_path / "manifest.json") != run["probe"]["manifest_sha256"]:
            raise ValueError("Saved probe manifest changed")
        probe = load_probe(probe_path, run["probe"]["identity"])
        model = CausalTransformer(
            width=config.width,
            layers=config.layers,
            heads=config.heads,
            feedforward=config.feedforward,
        ).to("cuda:0")
        model.load_state_dict(state["model"])
        schedule = DiffusionSchedule(
            timesteps=config.timesteps, sampling_steps=config.sampling_steps
        ).to("cuda:0")
        indices = list(range(len(dataset))) if args.all_validation_windows else [0]
        with model_time_limit(config.max_seconds):
            report = latent_prediction(
                model,
                schedule,
                dataset,
                indices=indices,
                device="cuda:0",
                seed=config.validation_seed,
                stabilization_level=config.stabilization_level,
                probe=probe,
            )
        report.update(
            checkpoint_sha256=digest,
            assets_index_sha256=sha256_file(args.assets),
            code_revision=args.code_revision,
            evaluation_gpu_uuid=uuid,
            status=(
                "untrained-readiness-smoke-not-scientific-results"
                if args.smoke_one
                else "fixed-final-validation"
            ),
        )
        write_json_new(args.output, report)
        print("DF_PREDICTION_REPORT", args.output, flush=True)


if __name__ == "__main__":
    main()
