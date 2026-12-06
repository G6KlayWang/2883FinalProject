"""Known-action prediction and copy-last reference on the same validation windows."""

import argparse
from pathlib import Path
import numpy as np
import torch
from scripts.common import (
    add_data_arguments,
    dataset,
    device_name,
    load_predictor,
    validate_representation,
)
from scripts.data.file_io import write_json_new
from scripts.encoders.probes import load_probe
from scripts.encoders.pose import (
    pose_targets,
    visibility_mask,
    group_scores,
    group_error_tensors,
)
from scripts.df.diffusion import DiffusionSchedule, sample_action_conditioned
from scripts.df.data import model_tokens
from scripts.lewm.rollout import sliding_rollout

HORIZONS = {1: 2, 2: 3, 4: 5, 8: 9}


def pose_scores(features, states, probe):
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
        "T_position": float(position),
        "T_angle": float(angle),
        "pusher_position": None,
        "score": None,
        "rows": len(states),
        "visible_rows": 0,
    }


@torch.inference_mode()
def evaluate(
    model, kind, settings, windows, probe, device, batch_size=64, seed=20261129
):
    model.eval()
    generated = {h: [] for h in HORIZONS}
    truth = {h: [] for h in HORIZONS}
    copied = []
    states = {h: [] for h in HORIZONS}
    generator = torch.Generator().manual_seed(seed)
    if kind == "df":
        schedule = DiffusionSchedule(
            timesteps=settings.get("timesteps", 1000),
            sampling_steps=settings.get("sampling_steps", 50),
        ).to(device)
    for start in range(0, len(windows), batch_size):
        samples = [
            windows[i] for i in range(start, min(start + batch_size, len(windows)))
        ]
        clean = torch.from_numpy(
            np.stack([model_tokens(sample) for sample in samples])
        ).to(device)
        if kind == "df":
            output = sample_action_conditioned(
                model, schedule, clean, generator=generator, stabilization_level=10
            )
        else:
            predictions = sliding_rollout(
                model, clean[:, :2, 10:], clean[:, 1:2, :10], clean[:, 2:, :10]
            )
        copied.append(clean[:, 1, 10:].cpu().numpy())
        for h, token in HORIZONS.items():
            generated[h].append(
                (output[:, token, 10:] if kind == "df" else predictions[:, h - 1])
                .cpu()
                .numpy()
            )
            truth[h].append(clean[:, token, 10:].cpu().numpy())
            ids = np.asarray(
                [
                    [s["metadata"]["episode_id"], s["metadata"]["frame_indices"][token]]
                    for s in samples
                ]
            )
            states[h].append(windows.prepared.states(ids))
    copy = np.concatenate(copied)
    result = {}
    for h in HORIZONS:
        predicted = np.concatenate(generated[h])
        true = np.concatenate(truth[h])
        labels = np.concatenate(states[h])
        result[str(h)] = {
            "feature_mse_within_arm_diagnostic": float(
                np.mean((predicted.astype(np.float64) - true) ** 2)
            ),
            "copy_last_feature_mse": float(
                np.mean((copy.astype(np.float64) - true) ** 2)
            ),
            "predicted_pose": pose_scores(predicted, labels, probe),
            "copy_last_pose": pose_scores(copy, labels, probe),
            "true_feature_probe_baseline": pose_scores(true, labels, probe),
        }
    return {
        "windows": len(windows),
        "split": "validation",
        "real_context_frames": [0, 1],
        "horizons": result,
        "predictor": kind,
        "seed": seed,
        "sampling": "single draw" if kind == "df" else "deterministic",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    device = device_name(args.device)
    model, kind, config, state = load_predictor(args.checkpoint, device)
    windows = dataset(args, "validation", 9)
    probe = load_probe(args.probe)
    validate_representation(windows, probe=probe, predictor_state=state)
    write_json_new(
        args.output,
        evaluate(
            model, kind, config, windows, probe, device, args.batch_size, args.seed
        ),
    )


if __name__ == "__main__":
    main()
