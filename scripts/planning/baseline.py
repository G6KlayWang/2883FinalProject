"""Copy-last-observed-effective-feature reference; no DF sampler or fitting."""

from pathlib import Path
import argparse
import json
import numpy as np
import torch
from scripts.data.file_io import sha256_file, write_json_new
from scripts.data.loader import MeasurementReader
from scripts.df.artifacts import load_dataset
from scripts.df.config import load_config
from scripts.df.validate import HORIZONS
from scripts.encoders.pose import (
    pose_targets,
    visibility_mask,
    group_scores,
    group_error_tensors,
)
from scripts.encoders.probes import load_probe

TRAINING_REVISION = "cd3ced5140fd7a14b696bac8d6e17d46bc7d3e7b"


def pose_scores(features: np.ndarray, states: np.ndarray, probe) -> dict:
    """Use the completed validation's saved scaling and pusher visibility rule."""
    prediction = probe.predict(features)
    targets = pose_targets(states)
    visible = visibility_mask(states, 15.0, "expanded_box")
    if visible.any():
        return group_scores(prediction, targets, probe.scaling.target_variance, visible)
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
        "rows": len(states),
    }


def copy_last_prediction(dataset, *, probe, indices: list[int]) -> dict:
    """Token1 is the last real context; future labels never enter the predictor."""
    if dataset.split != "validation" or not indices or dataset.horizon != 9:
        raise ValueError("Copy-last requires nonempty fixed W10 validation windows")
    if len(set(indices)) != len(indices) or any(
        type(i) is not int or not 0 <= i < len(dataset) for i in indices
    ):
        raise ValueError("Validation indices must be distinct and in range")
    reader = MeasurementReader(dataset.prepared, purpose="evaluation")
    last, true, states = [], {h: [] for h in HORIZONS}, {h: [] for h in HORIZONS}
    for index in indices:
        sample = dataset[index]
        # SequenceDataset already supplies the effective feature space, including C.
        last.append(sample["tokens"][0, 10:])
        metadata = sample["metadata"]
        frames = [metadata["frame_indices"][token] for token in HORIZONS.values()]
        labels = reader.read(metadata["episode_id"], frames)["state"]
        for row, (horizon, token) in enumerate(HORIZONS.items()):
            true[horizon].append(sample["tokens"][token - 1, 10:])
            states[horizon].append(labels[row])
    copied = np.stack(last)
    report = {
        "windows": len(indices),
        "context_token": 1,
        "horizons": {},
        "scope": "copy-last-context-effective-feature;no-diffusion;no-fitting",
    }
    for horizon in HORIZONS:
        truth, labels = np.stack(true[horizon]), np.stack(states[horizon])
        report["horizons"][str(horizon)] = {
            "feature_mse_within_arm_diagnostic": float(
                np.mean((copied.astype(np.float64) - truth) ** 2)
            ),
            "copy_last_pose": pose_scores(copied, labels, probe),
            "true_feature_probe_baseline": pose_scores(truth, labels, probe),
        }
    return report


def main() -> None:
    from scripts.planning.artifacts import verify_evaluation_source

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "assets", "prediction-report", "training-run", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    verify_evaluation_source(args.code_revision)
    config = load_config(args.config)
    prediction = json.loads(args.prediction_report.read_text())
    ledger = json.loads((args.training_run / "run_state.json").read_text())
    identity = ledger["identity"]
    if (
        prediction.get("status") != "fixed-final-validation"
        or prediction.get("assets_index_sha256") != sha256_file(args.assets)
        or prediction.get("checkpoint_sha256") != ledger["last_checkpoint_sha256"]
        or prediction.get("code_revision") != TRAINING_REVISION
        or identity["run"]["code_revision"] != TRAINING_REVISION
        or identity["run"]["run_id"] != args.run_id
        or identity["run"]["assets_index_sha256"] != sha256_file(args.assets)
        or identity["recipe"] != config.digest()
        or ledger["completed_updates"] != ledger["attempted_updates"]
        or ledger["completed_updates"] != config.max_updates
    ):
        raise ValueError("Completed prediction/training/assets identity mismatch")
    dataset, run = load_dataset(
        args.assets, args.run_id, "validation", horizon=config.window - 1
    )
    if prediction.get("windows") != len(dataset) or set(
        prediction.get("horizons", {})
    ) != {str(h) for h in HORIZONS}:
        raise ValueError(
            "Existing prediction does not cover exactly all validation windows/horizons"
        )
    probe_path = Path(run["probe"]["path"])
    if sha256_file(probe_path / "manifest.json") != run["probe"]["manifest_sha256"]:
        raise ValueError("Saved probe manifest changed")
    probe = load_probe(probe_path, run["probe"]["identity"])
    report = copy_last_prediction(
        dataset, probe=probe, indices=list(range(len(dataset)))
    )
    report.update(
        status="fixed-copy-last-validation",
        code_revision=args.code_revision,
        training_revision=TRAINING_REVISION,
        checkpoint_sha256=ledger["last_checkpoint_sha256"],
        assets_index_sha256=sha256_file(args.assets),
        run_id=args.run_id,
        encoder=run,
        dataset_identity=dataset.identity,
        prediction_report_sha256=sha256_file(args.prediction_report),
        training_ledger_sha256=sha256_file(args.training_run / "run_state.json"),
    )
    write_json_new(args.output, report)
    print("COPY_LAST_REPORT", args.output, flush=True)


if __name__ == "__main__":
    main()
