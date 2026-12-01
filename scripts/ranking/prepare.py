"""Freeze the 68 candidates and shared simulator outcomes before model inference."""

from pathlib import Path
import argparse
import json
import os

import numpy as np
from PIL import Image

from scripts.data.file_io import new_output, sha256_file, write_json_new
from scripts.data.loader import PreparedData
from scripts.df.artifacts import load_dataset
from scripts.df.normalization import ActionNormalizer
from scripts.planning.artifacts import verify_evaluation_source
from scripts.planning.config import PlanningConfig
from scripts.planning.simulator import PIN, reset_prefix, simulator_class
from scripts.planning.validation import validate_tasks
from scripts.ranking.candidates import build_candidate_manifest, candidate_bytes
from scripts.df.runtime import RUN_IDS


PLANNING_TASK_REVISION = "3368e757bdc40cd6549e1a5d34ecbf857ac58105"


def _write_bytes_new(path: Path, content: bytes) -> None:
    with new_output(path) as temporary:
        with temporary.open("wb") as target:
            target.write(content)
            target.flush()
            os.fsync(target.fileno())


def _resize_rgb_u8(image: np.ndarray) -> np.ndarray:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("Simulator must render uint8 HWC RGB")
    return np.asarray(
        Image.fromarray(image).resize((96, 96), Image.Resampling.BILINEAR)
    ).copy()


def _episode_arrays(
    prepared: PreparedData,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    actions, initial_states = {}, {}
    with prepared._open() as handle:
        for episode_id in prepared.manifest["splits"]["validation"]:
            episode = prepared.manifest["episodes"][episode_id]
            begin, length = episode["offset"], episode["length"]
            actions[episode_id] = np.asarray(
                handle["action"][begin : begin + length - 1], dtype=np.float64
            )
            initial_states[episode_id] = np.asarray(
                handle["state"][begin], dtype=np.float64
            )
    return actions, initial_states


def _write_outcomes(
    path: Path,
    *,
    states: np.ndarray,
    terminal_images: np.ndarray,
) -> None:
    with new_output(path) as temporary:
        with temporary.open("wb") as target:
            np.savez_compressed(
                target,
                states=states.astype(np.float32),
                terminal_images=terminal_images,
            )
            target.flush()
            os.fsync(target.fileno())


def prepare_candidates(
    *,
    tasks_record: dict,
    tasks_sha256: str,
    assets_sha256: str,
    candidate_output: Path,
    prepared: PreparedData,
    normalizer: ActionNormalizer,
    env_class,
    code_revision: str,
    source_path: Path,
    tasks_source_path: Path,
) -> dict:
    matched = tasks_record["scopes"]["matched"]
    if len(matched) != 54 or tasks_record["code_revision"] != PLANNING_TASK_REVISION:
        raise ValueError("Ranking requires the frozen 54-task matched-v2 population")
    bounds = tasks_record["action_bounds"]
    actions_by_episode, initial_states = _episode_arrays(prepared)
    candidate_record = build_candidate_manifest(
        matched,
        prepared.manifest["splits"]["validation"],
        actions_by_episode,
        action_std=normalizer.std,
        bounds=bounds,
    )
    candidate_record["identity"] = {
        "code_revision": code_revision,
        "planning_task_revision": tasks_record["code_revision"],
        "planning_recipe_digest": tasks_record["recipe_digest"],
        "tasks_sha256": tasks_sha256,
        "tasks_source_path": str(tasks_source_path.resolve()),
        "assets_index_sha256": assets_sha256,
        "dataset_source": prepared.manifest["source"],
        "normalizer_digest": normalizer.digest,
        "simulator": PIN,
        "simulator_source": str(source_path.resolve()),
        "task_population": "all54-matched-v2-validation-tasks",
    }

    candidate_output.mkdir(parents=True, exist_ok=False)
    candidate_path = candidate_output / "candidates.json"
    _write_bytes_new(candidate_path, candidate_bytes(candidate_record))
    candidate_sha256 = sha256_file(candidate_path)

    states = np.empty((54, 68, 6, 7), dtype=np.float32)
    terminal_images = np.empty((54, 68, 96, 96, 3), dtype=np.uint8)
    env = env_class(resolution=224, relative=True)
    expert_matches = 0
    start_matches = 0
    try:
        for task_index, (task, candidate_task) in enumerate(
            zip(matched, candidate_record["tasks"])
        ):
            episode_id = task["episode_id"]
            episode_actions = actions_by_episode[episode_id]
            initial = initial_states[episode_id]
            for candidate_index, candidate in enumerate(candidate_task["candidates"]):
                reset_prefix(env, initial, episode_actions, task["offset"])
                start = env._get_obs().copy()
                if not np.array_equal(start, np.asarray(task["start_state"])):
                    raise ValueError(f"Simulator prefix mismatch for {task['task_id']}")
                start_matches += 1
                states[task_index, candidate_index, 0] = start
                sequence = np.asarray(candidate["actions"], dtype=np.float64)
                if sequence.shape != (25, 2) or not np.isfinite(sequence).all():
                    raise ValueError("Candidate actions must be finite (25,2)")
                for block in range(5):
                    for action in sequence[block * 5 : (block + 1) * 5]:
                        env.step(action)
                    states[task_index, candidate_index, block + 1] = (
                        env._get_obs().copy()
                    )
                terminal_images[task_index, candidate_index] = _resize_rgb_u8(
                    env.render()
                )
                if candidate_index == 0:
                    expert_matches += int(
                        np.array_equal(
                            states[task_index, candidate_index, -1],
                            np.asarray(task["goal_state"], dtype=np.float32),
                        )
                    )
            print("CANDIDATES_SIMULATED", task["task_id"], flush=True)
    finally:
        env.close()
    if expert_matches != 54:
        raise ValueError(
            f"Expert positive control failed: exact goal replay {expert_matches}/54"
        )
    if not np.isfinite(states).all():
        raise FloatingPointError("Candidate simulator states are nonfinite")

    outcomes_path = candidate_output / "outcomes.npz"
    _write_outcomes(outcomes_path, states=states, terminal_images=terminal_images)
    index = {
        **candidate_record["identity"],
        "status": "completed",
        "candidate_manifest": candidate_path.name,
        "candidate_sha256": candidate_sha256,
        "outcomes_file": outcomes_path.name,
        "outcomes_sha256": sha256_file(outcomes_path),
        "outcomes_shapes": {
            "states": list(states.shape),
            "terminal_images": list(terminal_images.shape),
        },
        "candidate_count_per_task": 68,
        "matched_tasks": 54,
        "simulator_rollouts": 54 * 68,
        "exact_start_state_matches": start_matches,
        "expert_exact_goal_replays": expert_matches,
        "all_states_finite": True,
        "first_model_call_has_not_occurred": True,
    }
    write_json_new(candidate_output / "index.json", index)
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--simulator-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(
            "Candidate output must be fresh; preserve prior artifacts"
        )
    verify_evaluation_source(args.code_revision)
    config = PlanningConfig.load(args.config)
    assets_sha256, tasks_sha256 = sha256_file(args.assets), sha256_file(args.tasks)
    tasks_record = json.loads(args.tasks.read_text())
    dataset, _ = load_dataset(args.assets, RUN_IDS[0], "validation", horizon=9)
    validate_tasks(
        tasks_record,
        dataset.prepared,
        config,
        assets_sha256=assets_sha256,
        revision=PLANNING_TASK_REVISION,
        normalizer=dataset.normalizer,
    )
    manifest_source = dataset.prepared.manifest["source"]
    normalizer_path = args.assets.parent / "action-normalizer.json"
    asset_index = json.loads(args.assets.read_text())
    normalizer = ActionNormalizer.load(
        normalizer_path, asset_index["normalizer_identity"]
    )
    if normalizer.digest != dataset.normalizer.digest:
        raise ValueError("Candidate normalizer differs from the prepared dataset")
    result = prepare_candidates(
        tasks_record=tasks_record,
        tasks_sha256=tasks_sha256,
        assets_sha256=assets_sha256,
        candidate_output=args.output,
        prepared=dataset.prepared,
        normalizer=normalizer,
        env_class=simulator_class(args.simulator_source),
        code_revision=args.code_revision,
        source_path=args.simulator_source,
        tasks_source_path=args.tasks,
    )
    result["hdf5_sha256"] = manifest_source["hdf5_sha256"]
    print("RANKING_CANDIDATES_READY", json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
