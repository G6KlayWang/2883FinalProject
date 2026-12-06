"""Prepare the shared validation goals by exact episode-start prefix replay."""

import argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
from scripts.common import prepared_data
from scripts.data.file_io import read_json, write_json_new
from scripts.planning.simulator import simulator_class, reset_prefix, state_errors


def episode_data(prepared, episode_id):
    if episode_id not in prepared.splits["validation"]:
        raise ValueError("Tasks use validation only")
    episode = prepared.episodes[episode_id]
    with prepared._open() as handle:
        initial = np.asarray(handle["state"][episode["offset"]], dtype=np.float64)
        actions = np.asarray(
            handle["action"][
                episode["offset"] : episode["offset"] + episode["length"] - 1
            ],
            dtype=np.float64,
        )
    return initial, actions


def training_bounds(prepared):
    low, high = np.full(2, np.inf), np.full(2, -np.inf)
    with prepared._open() as handle:
        for episode in prepared._episodes("train"):
            used = (episode["length"] - 1) // 5 * 5
            if not used:
                continue
            values = np.asarray(
                handle["action"][episode["offset"] : episode["offset"] + used]
            )
            low = np.minimum(low, values.min(0))
            high = np.maximum(high, values.max(0))
    return {"min": low.tolist(), "max": high.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", type=Path, required=True)
    parser.add_argument("--simulator-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-family", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument(
        "--definitions",
        type=Path,
        help="Use the paper benchmark definitions instead of generating new tasks",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    prepared, _ = prepared_data(args.data_config)
    if args.definitions is not None:
        definitions = read_json(args.definitions)
        tasks = definitions["matched"]
        if len(tasks) != 54 or sorted(task["task_index"] for task in tasks) != list(
            range(54)
        ):
            raise ValueError("Paper benchmark requires exactly54 unique task indices")
        env = simulator_class(args.simulator_source)(resolution=224, relative=True)
        args.output.mkdir(parents=True)
        try:
            for task in tasks:
                initial, actions = episode_data(prepared, task["episode_id"])
                if task["offset"] % 5 or task["offset"] + 25 > len(actions):
                    raise ValueError("Task lies outside complete phase0 actions")
                reset_prefix(env, initial, actions, task["offset"])
                if not np.allclose(
                    env._get_obs(), task["start_state"], rtol=0, atol=1e-4
                ):
                    raise ValueError(
                        "Replayed start differs from saved benchmark: "
                        + task["task_id"]
                    )
                for action in actions[task["offset"] : task["offset"] + 25]:
                    env.step(action)
                if not np.allclose(
                    env._get_obs(), task["goal_state"], rtol=0, atol=1e-4
                ):
                    raise ValueError(
                        "Replayed goal differs from saved benchmark: " + task["task_id"]
                    )
                Image.fromarray(env.render()).save(args.output / task["goal_image"])
        finally:
            env.close()
        write_json_new(
            args.output / "tasks.json",
            {
                "seed": definitions["seed"],
                "matched": tasks,
                "action_bounds": definitions["action_bounds"],
                "scope": "paper benchmark; replayed saved states",
            },
        )
        return
    grouped = defaultdict(list)
    for episode in prepared._episodes("validation"):
        grouped[episode["family_id"]].append(episode["episode_id"])
    env = simulator_class(args.simulator_source)(resolution=224, relative=True)
    generator = np.random.default_rng(args.seed)
    tasks = []
    args.output.mkdir(parents=True)
    try:
        for family in sorted(grouped):
            found = 0
            for eid in generator.permutation(grouped[family]).tolist():
                initial, actions = episode_data(prepared, eid)
                for offset in generator.permutation(
                    np.arange(0, len(actions) - 24, 5)
                ).tolist():
                    reset_prefix(env, initial, actions, offset)
                    start = env._get_obs().copy()
                    for action in actions[offset : offset + 25]:
                        env.step(action)
                    goal = env._get_obs().copy()
                    image = env.render().copy()
                    if state_errors(start, goal)["native_success"]:
                        continue
                    index = len(tasks)
                    task_id = f"matched-{index:03d}"
                    Image.fromarray(image).save(args.output / (task_id + "-goal.png"))
                    tasks.append(
                        {
                            "task_id": task_id,
                            "task_index": index,
                            "episode_id": eid,
                            "family_id": family,
                            "offset": offset,
                            "start_state": start.tolist(),
                            "goal_state": goal.tolist(),
                            "goal_image": task_id + "-goal.png",
                        }
                    )
                    found += 1
                    break
                if found == args.per_family:
                    break
            if found != args.per_family:
                raise ValueError("Not enough suitable validation episodes")
    finally:
        env.close()
    write_json_new(
        args.output / "tasks.json",
        {
            "seed": args.seed,
            "matched": tasks,
            "action_bounds": training_bounds(prepared),
            "scope": "validation families; prefix replay; rendered goals",
        },
    )


def load_tasks(path, prepared):
    record = read_json(path)
    tasks = record.get("matched", record.get("scopes", {}).get("matched"))
    if not tasks or len({t["task_id"] for t in tasks}) != len(tasks):
        raise ValueError("Task IDs must be unique")
    for task in tasks:
        if (
            task["episode_id"] not in prepared.splits["validation"]
            or task["offset"] % 5
            or task["offset"] + 25 >= prepared.episodes[task["episode_id"]]["length"]
        ):
            raise ValueError("Task crosses validation/episode/phase0 boundary")
    return tasks, record["action_bounds"]


if __name__ == "__main__":
    main()
