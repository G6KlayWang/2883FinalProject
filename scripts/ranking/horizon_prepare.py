"""Replay frozen candidates once to render frames at short horizons 1 and 2."""

from pathlib import Path
import argparse
import json
import os

import numpy as np
from PIL import Image

from scripts.data.file_io import sha256_file, write_json_new
from scripts.df.artifacts import load_dataset
from scripts.df.runtime import RUN_IDS
from scripts.planning.config import PlanningConfig
from scripts.planning.simulator import PIN, reset_prefix, simulator_class
from scripts.planning.validation import validate_tasks
from scripts.ranking.horizon_provenance import (
    load_frozen_candidate_inputs,
    t_moved_tasks,
    verify_source,
)
from scripts.ranking.prepare import PLANNING_TASK_REVISION


def resize_rgb_u8(image: np.ndarray) -> np.ndarray:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("Simulator must render uint8 HWC RGB")
    return np.asarray(
        Image.fromarray(image).resize((96, 96), Image.Resampling.BILINEAR)
    ).copy()


def replay_horizon_frames(
    tasks: list[dict],
    candidates: list[dict],
    states: np.ndarray,
    terminal_images: np.ndarray,
    initial_states: dict[int, np.ndarray],
    actions_by_episode: dict[int, np.ndarray],
    env_class,
) -> tuple[np.ndarray, int]:
    if states.shape != (54, 68, 6, 7):
        raise ValueError("Frozen outcomes states have an unexpected shape")
    if terminal_images.shape != (54, 68, 96, 96, 3):
        raise ValueError("Frozen terminal images have an unexpected shape")
    frames = np.empty((54, 68, 2, 96, 96, 3), dtype=np.uint8)
    env = env_class(resolution=224, relative=True)
    matches = 0
    try:
        for task_index, (task, candidate_task) in enumerate(zip(tasks, candidates)):
            episode_id = task["episode_id"]
            for candidate_index, candidate in enumerate(candidate_task["candidates"]):
                reset_prefix(
                    env,
                    initial_states[episode_id],
                    actions_by_episode[episode_id],
                    task["offset"],
                )
                if not np.array_equal(
                    env._get_obs().astype(np.float32),
                    states[task_index, candidate_index, 0],
                ):
                    raise ValueError(
                        f"Replay start mismatch: {task['task_id']} "
                        f"candidate {candidate_index}"
                    )
                for block in range(1, 6):
                    for action in np.asarray(candidate["actions"])[
                        (block - 1) * 5 : block * 5
                    ]:
                        env.step(action.astype(np.float64))
                    actual_state = env._get_obs().astype(np.float32)
                    if not np.array_equal(
                        actual_state, states[task_index, candidate_index, block]
                    ):
                        raise ValueError(
                            f"Replay state mismatch: {task['task_id']} candidate "
                            f"{candidate_index} block {block}"
                        )
                    if block in (1, 2, 5):
                        image = resize_rgb_u8(env.render())
                        if block == 5:
                            if not np.array_equal(
                                image, terminal_images[task_index, candidate_index]
                            ):
                                raise ValueError(
                                    f"Terminal render mismatch: {task['task_id']} "
                                    f"candidate {candidate_index}"
                                )
                            matches += 1
                        else:
                            frames[task_index, candidate_index, block - 1] = image
            print("HORIZON_REPLAY_DONE", task["task_id"], flush=True)
    finally:
        env.close()
    if matches != 54 * 68:
        raise ValueError(f"Terminal frame checks incomplete: {matches}/3672")
    return frames, matches


def _episode_inputs(prepared):
    actions_by_episode = {}
    initial_states = {}
    with prepared._open() as handle:
        for episode_id in prepared.manifest["splits"]["validation"]:
            entry = prepared.manifest["episodes"][episode_id]
            offset, length = entry["offset"], entry["length"]
            actions_by_episode[episode_id] = np.asarray(
                handle["action"][offset : offset + length - 1], dtype=np.float64
            )
            initial_states[episode_id] = np.asarray(
                handle["state"][offset], dtype=np.float64
            )
    return initial_states, actions_by_episode


def prepare(
    *,
    args,
    tasks: dict,
    candidate_record: dict,
    outcomes: dict,
    candidate_hashes: dict,
    prepared,
) -> dict:
    task_rows = tasks["scopes"]["matched"]
    candidate_tasks = candidate_record["tasks"]
    if len(task_rows) != 54 or len(candidate_tasks) != 54:
        raise ValueError("Expected the frozen 54-task matched population")
    initial_states, actions_by_episode = _episode_inputs(prepared)
    frames, terminal_matches = replay_horizon_frames(
        task_rows,
        candidate_tasks,
        outcomes["states"],
        outcomes["terminal_images"],
        initial_states,
        actions_by_episode,
        simulator_class(args.simulator_source),
    )
    moved = t_moved_tasks(outcomes["states"])
    args.output.mkdir(parents=True, exist_ok=False)
    frames_path = args.output / "horizon_frames.npz"
    with frames_path.open("xb") as stream:
        np.savez_compressed(stream, frames=frames)
        stream.flush()
        os.fsync(stream.fileno())
    index = {
        "status": "completed",
        "code_revision": args.code_revision,
        "planning_task_revision": PLANNING_TASK_REVISION,
        "simulator": PIN,
        "tasks_sha256": sha256_file(args.tasks),
        "assets_index_sha256": sha256_file(args.assets),
        **candidate_hashes,
        "candidate_revision": candidate_record["identity"]["code_revision"],
        "hdf5_sha256": candidate_record["identity"]["dataset_source"]["hdf5_sha256"],
        "tasks_source_path": str(args.tasks.resolve()),
        "simulator_source": str(args.simulator_source.resolve()),
        "frames_file": frames_path.name,
        "frames_sha256": sha256_file(frames_path),
        "frames_shape": list(frames.shape),
        "frames_dtype": str(frames.dtype),
        "t_moved_threshold_px": 1.0,
        "t_moved_task_indices": moved,
        "t_moved_counts": {key: len(value) for key, value in moved.items()},
        "replayed_state_boundaries": 54 * 68 * 5,
        "replayed_start_states": 54 * 68,
        "exact_block5_frame_matches": terminal_matches,
        "sampled_or_exhaustive": "exhaustive: all 54*68 candidate replays",
    }
    write_json_new(args.output / "index.json", index)
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "config",
        "assets",
        "tasks",
        "simulator-source",
        "candidates",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    for name in (
        "config",
        "assets",
        "tasks",
        "simulator_source",
        "candidates",
        "output",
    ):
        setattr(args, name, getattr(args, name).resolve())
    if args.output.exists():
        raise FileExistsError("Horizon preparation output must be fresh")
    verify_source(args.code_revision)
    candidate_index, candidate_record, outcomes, candidate_hashes = (
        load_frozen_candidate_inputs(args.candidates, args.tasks, args.assets)
    )
    del candidate_index
    planning_config = PlanningConfig.load(args.config)
    tasks_record = json.loads(args.tasks.read_text())
    tasks_record["tasks_source_path"] = str(args.tasks)
    dataset, _ = load_dataset(args.assets, RUN_IDS[0], "validation", horizon=9)
    validate_tasks(
        tasks_record,
        dataset.prepared,
        planning_config,
        assets_sha256=sha256_file(args.assets),
        revision=PLANNING_TASK_REVISION,
        normalizer=dataset.normalizer,
    )
    index = prepare(
        args=args,
        tasks=tasks_record,
        candidate_record=candidate_record,
        outcomes=outcomes,
        candidate_hashes=candidate_hashes,
        prepared=dataset.prepared,
    )
    print("HORIZON_FRAMES_READY", json.dumps(index, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
