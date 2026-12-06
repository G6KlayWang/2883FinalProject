"""Prepare shared action candidates and simulator outcomes for ranking diagnostics."""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from scripts.common import prepared_data
from scripts.data.file_io import read_json, write_json_new
from scripts.planning.tasks import load_tasks, episode_data
from scripts.planning.simulator import simulator_class, reset_prefix
from scripts.ranking.candidates import build_candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--simulator-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--candidates",
        type=Path,
        help="Exact paper candidate pool; omit only for a new benchmark",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    prepared, normalizer = prepared_data(args.data_config)
    tasks, bounds = load_tasks(args.tasks, prepared)
    actions = {
        eid: episode_data(prepared, eid)[1] for eid in prepared.splits["validation"]
    }
    if args.candidates:
        candidates = read_json(args.candidates)
        if len(candidates["tasks"]) != len(tasks):
            raise ValueError("Candidate task count differs")
        for task, record in zip(tasks, candidates["tasks"]):
            if any(
                record.get(key) != expected
                for key, expected in (
                    ("task_id", task["task_id"]),
                    ("task_index", task["task_index"]),
                    ("expert_episode_id", task["episode_id"]),
                    ("expert_offset", task["offset"]),
                )
            ):
                raise ValueError("Candidate task identity/order differs")
            rows = record["candidates"]
            expected_labels = ["E"] + ["D"] * 63 + ["N-0.1", "N-0.3", "N-1.0", "H"]
            if [row["label"] for row in rows] != expected_labels:
                raise ValueError("Paper candidate labels/order differ")
            if any(
                np.asarray(row["actions"]).shape != (25, 2)
                or not np.isfinite(row["actions"]).all()
                for row in rows
            ):
                raise ValueError("Candidates require finite25x2 executed actions")
            expert = actions[task["episode_id"]][task["offset"] : task["offset"] + 25]
            if not np.array_equal(np.asarray(rows[0]["actions"]), expert):
                raise ValueError(
                    "Expert candidate differs from the saved task trajectory"
                )
    else:
        candidates = build_candidates(
            tasks,
            prepared.splits["validation"],
            actions,
            action_std=normalizer.std,
            bounds=bounds,
        )
    args.output.mkdir(parents=True)
    states = np.empty((len(tasks), 68, 6, 7), dtype=np.float32)
    frames = np.lib.format.open_memmap(
        args.output / "frames.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(len(tasks), 68, 3, 96, 96, 3),
    )
    env = simulator_class(args.simulator_source)(resolution=224, relative=True)
    try:
        for task_index, (task, record) in enumerate(zip(tasks, candidates["tasks"])):
            initial, _ = episode_data(prepared, task["episode_id"])
            prefix = actions[task["episode_id"]]
            for index, candidate in enumerate(record["candidates"]):
                reset_prefix(env, initial, prefix, task["offset"])
                if not np.array_equal(env._get_obs(), np.asarray(task["start_state"])):
                    raise ValueError("Prefix replay differs from task start")
                states[task_index, index, 0] = env._get_obs()
                for block in range(5):
                    for action in np.asarray(candidate["actions"])[
                        block * 5 : (block + 1) * 5
                    ]:
                        env.step(action)
                    states[task_index, index, block + 1] = env._get_obs()
                    if block + 1 in (1, 2, 5):
                        frame_slot = {1: 0, 2: 1, 5: 2}[block + 1]
                        frames[task_index, index, frame_slot] = np.asarray(
                            Image.fromarray(env.render()).resize(
                                (96, 96), Image.Resampling.BILINEAR
                            )
                        )
            print("Prepared", task["task_id"], flush=True)
    finally:
        env.close()
    frames.flush()
    np.save(args.output / "states.npy", states)
    write_json_new(args.output / "candidates.json", candidates)
    write_json_new(
        args.output / "tasks.json", {"tasks": tasks, "action_bounds": bounds}
    )


if __name__ == "__main__":
    main()
