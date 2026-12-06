"""Short/five-block ranking, true-vs-predicted selection and optional8-draw diagnostics."""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from scripts.common import (
    add_data_arguments,
    dataset,
    device_name,
    load_encoder,
    load_predictor,
    validate_representation,
)
from scripts.data.file_io import read_json, write_json_new
from scripts.df.diffusion import DiffusionSchedule
from scripts.lewm.rollout import sliding_rollout
from scripts.planning.artifacts import encode_images
from scripts.planning.planner import context_tokens
from scripts.planning.simulator import simulator_class, reset_prefix
from scripts.planning.tasks import load_tasks, episode_data
from scripts.encoders.rng import keyed_seed
from scripts.encoders.selector import score_distractor_selection
from scripts.ranking.sampling import sample_known_actions
from scripts.ranking.scores import _score_horizon, _encode_resized, _rank, _spearman
from scripts.ranking.noise import _score_task_horizons


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--encoder-checkpoint", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--simulator-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, choices=(1, 8), default=1)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    device = device_name(args.device)
    windows = dataset(args, "validation", 9)
    model, kind, config, _ = load_predictor(args.checkpoint, device)
    if kind == "lewm" and args.draws != 1:
        raise ValueError("LEWM has one deterministic pass")
    encoder, encoder_config = load_encoder(
        args.encoder_checkpoint, device, args.transform
    )
    if windows.cache.config.get("arm", "unspecified") not in (
        "unspecified",
        encoder_config["arm"],
    ):
        raise ValueError("Cache and encoder arms differ")
    validate_representation(windows, encoder_config=encoder_config)
    tasks, _ = load_tasks(args.tasks, windows.prepared)
    prepared_tasks = read_json(args.prepared / "tasks.json")["tasks"]
    if tasks != prepared_tasks:
        raise ValueError("Prepared outcomes use different tasks")
    candidate_records = read_json(args.prepared / "candidates.json")["tasks"]
    states = np.load(args.prepared / "states.npy", mmap_mode="r", allow_pickle=False)
    frames = np.load(args.prepared / "frames.npy", mmap_mode="r", allow_pickle=False)
    if states.shape != (len(tasks), 68, 6, 7) or frames.shape != (
        len(tasks),
        68,
        3,
        96,
        96,
        3,
    ):
        raise ValueError("Prepared outcome shapes changed")
    args.output.mkdir(parents=True)
    if kind == "df":
        schedule = DiffusionSchedule(
            timesteps=config.get("timesteps", 1000),
            sampling_steps=config.get("sampling_steps", 50),
        ).to(device)
    env = simulator_class(args.simulator_source)(resolution=224, relative=True)
    summaries = []
    try:
        for index, (task, record) in enumerate(zip(tasks, candidate_records)):
            if task["task_id"] != record["task_id"]:
                raise ValueError("Candidate task order changed")
            initial, actions = episode_data(windows.prepared, task["episode_id"])
            observed_frames, blocks = reset_prefix(
                env, initial, actions, task["offset"]
            )
            begin = max(0, len(observed_frames) - (3 if kind == "lewm" else 5))
            observed = encode_images(encoder, observed_frames[begin:], device=device)
            observed_blocks = blocks[begin:]
            candidates = record["candidates"]
            normalized = windows.normalizer.apply(
                np.asarray([c["actions"] for c in candidates]).reshape(-1, 2)
            ).reshape(68, 5, 10)
            future = torch.from_numpy(normalized).to(device)
            with Image.open(args.tasks.parent / task["goal_image"]) as image:
                goal = encode_images(
                    encoder, [np.asarray(image.convert("RGB"))], device=device
                )[0]
            true = {
                h: _encode_resized(encoder, frames[index, :, slot], device=device)
                for slot, h in enumerate((1, 2, 5))
            }
            predictions = {h: [] for h in (1, 2, 5)}
            for draw in range(args.draws):
                if kind == "df":
                    context = context_tokens(
                        observed, observed_blocks, windows.normalizer
                    )
                    seed = (
                        keyed_seed(20261130, "ranking-sampler", task["task_index"])
                        if draw == 0
                        else keyed_seed(
                            20261130, "ranking-sampler-repeat", task["task_index"], draw
                        )
                    )
                    output = sample_known_actions(
                        model,
                        schedule,
                        context,
                        future,
                        generator=torch.Generator().manual_seed(seed),
                        stabilization_level=10,
                    )[:, :, 10:]
                else:
                    previous = np.asarray(
                        [
                            windows.normalizer.apply(block).reshape(10)
                            for block in observed_blocks
                        ],
                        dtype=np.float32,
                    ).reshape(-1, 10)
                    output = sliding_rollout(
                        model,
                        observed[None].expand(68, -1, -1),
                        torch.from_numpy(previous).to(device)[None].expand(68, -1, -1),
                        future,
                    )
                for h in predictions:
                    predictions[h].append(output[:, h - 1])
            metrics = {}
            selection = {}
            for horizon in (1, 2, 5):
                metric = _score_horizon(
                    candidates,
                    predictions[horizon][0],
                    true[horizon],
                    states[index, :, horizon],
                    (
                        states[index, 0, horizon].astype(np.float64)
                        if horizon < 5
                        else None
                    ),
                    np.asarray(task["goal_state"]),
                    goal,
                )
                physical = [
                    row[
                        (
                            "physical_to_horizon_goal"
                            if horizon < 5
                            else "physical_to_five_block_goal"
                        )
                    ]
                    for row in metric["candidates"]
                ]
                selection[str(horizon)] = {}
                for label, scores in [
                    ("predicted", metric["predicted_feature_distances"]),
                    ("true_feature", metric["true_feature_distances"]),
                ]:
                    if args.draws == 8 and label == "predicted":
                        scores = (
                            torch.stack(
                                [
                                    (
                                        pred - goal
                                        if horizon == 5
                                        else pred - true[horizon][0]
                                    )
                                    .square()
                                    .sum(-1)
                                    for pred in predictions[horizon]
                                ]
                            )
                            .mean(0)
                            .cpu()
                            .tolist()
                        )
                    selected = score_distractor_selection(
                        candidates,
                        np.asarray(scores),
                        np.asarray([p["native_position_distance"] for p in physical]),
                    )
                    selected["physical"] = physical[
                        selected["selected_candidate_index"]
                    ]
                    selection[str(horizon)][label] = selected
                metrics[str(horizon)] = metric
            noise = None
            if args.draws == 8:
                noise = _score_task_horizons(
                    {h: torch.stack(v) for h, v in predictions.items()},
                    true,
                    {h: true[h][0] if h < 5 else goal for h in true},
                    states[index],
                    task,
                    candidates,
                )
            row = {
                "task_id": task["task_id"],
                "task_index": task["task_index"],
                "family_id": task["family_id"],
                "horizons": metrics,
                "selection_among_63": selection,
                "eight_draw": noise,
                "context_frames": len(observed),
            }
            write_json_new(args.output / (task["task_id"] + ".json"), row)
            summaries.append(row)
            print("Ranked", task["task_id"], flush=True)
    finally:
        env.close()
    report = {
        "kind": kind,
        "arm": encoder_config["arm"],
        "draws": args.draws,
        "tasks": len(summaries),
        "horizons": {},
    }
    for h in ("1", "2", "5"):
        report["horizons"][h] = {
            "median_expert_rank_draw0": float(
                np.median(
                    [
                        r["horizons"][h]["expert_rank_predicted_recorded64"]
                        for r in summaries
                    ]
                )
            ),
            "selection_successes": {
                label: sum(
                    r["selection_among_63"][h][label]["physical"]["native_success"]
                    for r in summaries
                )
                for label in ("predicted", "true_feature")
            },
        }
    write_json_new(args.output / "report.json", report)


if __name__ == "__main__":
    main()
