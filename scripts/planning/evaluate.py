"""Evaluate DF guided planning or LEWM CEM on the same task and success definitions."""

import argparse
from pathlib import Path
import json
from PIL import Image
import numpy as np
from scripts.common import (
    add_data_arguments,
    dataset,
    device_name,
    load_predictor,
    validate_representation,
    load_encoder,
)
from scripts.data.file_io import write_json_new
from scripts.df.diffusion import DiffusionSchedule
from scripts.planning.config import PlanningConfig
from scripts.planning.tasks import load_tasks, episode_data
from scripts.planning.simulator import simulator_class
from scripts.planning.planner import run_task as run_df
from scripts.lewm.planning.planner import run_task as run_lewm
from scripts.lewm.planning.cem import Solver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--encoder-checkpoint", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--simulator-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task-ids", nargs="+")
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--shard-count", type=int)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    device = device_name(args.device)
    windows = dataset(args, "validation", 9)
    model, kind, config, _ = load_predictor(args.checkpoint, device)
    encoder, encoder_cfg = load_encoder(args.encoder_checkpoint, device, args.transform)
    if windows.cache.config.get("arm", "unspecified") not in (
        "unspecified",
        encoder_cfg["arm"],
    ):
        raise ValueError("Feature cache and encoder arm differ")
    validate_representation(windows, encoder_config=encoder_cfg)
    tasks, bounds = load_tasks(args.tasks, windows.prepared)
    if args.task_ids:
        tasks = [task for task in tasks if task["task_id"] in args.task_ids]
    elif args.shard_count is not None:
        if args.shard_index is None or not 0 <= args.shard_index < args.shard_count:
            raise ValueError("Invalid shard index/count")
        tasks = [
            task
            for task in tasks
            if task["task_index"] % args.shard_count == args.shard_index
        ]
    if not tasks:
        raise ValueError("Empty task selection")
    env = simulator_class(args.simulator_source)(resolution=224, relative=True)
    args.output.mkdir(parents=True)
    completed = []
    if kind == "df":
        schedule = DiffusionSchedule(
            timesteps=config.get("timesteps", 1000),
            sampling_steps=config.get("sampling_steps", 50),
        ).to(device)
    else:
        solver = Solver(model)
    try:
        with (args.output / "progress.jsonl").open("x") as stream:

            def progress(row):
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                print(row["task_id"], row["boundary"]["block"], flush=True)

            for original in tasks:
                task = dict(original, _bounds=bounds)
                initial, actions = episode_data(windows.prepared, task["episode_id"])
                with Image.open(args.tasks.parent / task["goal_image"]) as image:
                    goal = np.asarray(image.convert("RGB"))
                if kind == "df":
                    result = run_df(
                        env,
                        model,
                        schedule,
                        encoder,
                        windows,
                        task,
                        initial,
                        actions,
                        goal,
                        PlanningConfig(),
                        device=device,
                        pilot=False,
                        progress=progress,
                    )
                else:
                    result = run_lewm(
                        env,
                        encoder,
                        windows,
                        task,
                        initial,
                        actions,
                        goal,
                        solver,
                        device=device,
                        progress=progress,
                    )
                write_json_new(args.output / (task["task_id"] + ".json"), result)
                completed.append(result)
    finally:
        env.close()
    write_json_new(
        args.output / "report.json",
        {
            "kind": kind,
            "arm": encoder_cfg["arm"],
            "tasks": len(completed),
            "task_ids": [r["task_id"] for r in completed],
            "success_any_count": sum(r["success_any"] for r in completed),
            "success_final_count": sum(r["final"]["native_success"] for r in completed),
            "history_frames": 3 if kind == "lewm" else 5,
            "D_label": (
                "raw, failed encoder moment gate in reported experiment"
                if encoder_cfg["arm"] == "D"
                else None
            ),
        },
    )


if __name__ == "__main__":
    main()
