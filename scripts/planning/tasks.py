"""Freeze validation-only visual tasks and model-free references before inference."""

from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from PIL import Image
from scripts.data.file_io import sha256_file, write_json_new
from scripts.data.loader import PreparedData
from scripts.df.normalization import ActionNormalizer
from scripts.planning.config import PlanningConfig
from scripts.planning.simulator import simulator_class, reset_prefix, state_errors, PIN


def training_bounds(prepared: PreparedData, normalizer: ActionNormalizer) -> dict:
    low, high = np.full(2, np.inf), np.full(2, -np.inf)
    digest, count = hashlib.sha256(), 0
    with prepared._open() as h:
        for eid in prepared.manifest["splits"]["train"]:
            ep = prepared.manifest["episodes"][eid]
            used = (ep["length"] - 1) // 5 * 5
            if not used:
                continue
            values = np.asarray(
                h["action"][ep["offset"] : ep["offset"] + used], dtype=np.float64
            )
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite training action bounds")
            low, high = np.minimum(low, values.min(0)), np.maximum(high, values.max(0))
            digest.update(
                np.column_stack((np.full(used, eid), np.arange(used)))
                .astype("<i8")
                .tobytes()
            )
            count += used
    if (
        count != normalizer.count
        or digest.hexdigest() != normalizer.identity["row_digest"]
    ):
        raise ValueError("Action bounds and frozen normalizer training rows differ")
    return {
        "min": low.tolist(),
        "max": high.tolist(),
        "count": count,
        "row_digest": digest.hexdigest(),
        "split": "train",
        "normalizer_digest": normalizer.digest,
    }


def episode_data(
    prepared: PreparedData, episode_id: int
) -> tuple[np.ndarray, np.ndarray]:
    if episode_id not in prepared.manifest["splits"]["validation"]:
        raise ValueError("Planning only opens validation episode trajectories")
    ep = prepared.manifest["episodes"][episode_id]
    with prepared._open() as h:
        initial = np.asarray(h["state"][ep["offset"]], dtype=np.float64)
        actions = np.asarray(
            h["action"][ep["offset"] : ep["offset"] + ep["length"] - 1],
            dtype=np.float64,
        )
    return initial, actions


def freeze_tasks(
    prepared: PreparedData,
    env_class,
    config: PlanningConfig,
    output: Path,
    *,
    assets_sha256: str,
    bounds: dict,
    revision: str,
) -> Path:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    groups = {g["family_id"]: g["episode_ids"] for g in prepared.manifest["families"]}
    env = env_class(resolution=224, relative=True)
    scopes, selected = {}, set()
    for scope, seed, per_family in (
        ("matched", config.selection_seed, config.matched_per_family),
        ("pilot", config.pilot_seed, config.pilot_per_family),
    ):
        rng, tasks = np.random.default_rng(seed), []
        for family in prepared.manifest["family_splits"]["validation"]:
            found = 0
            for eid in rng.permutation(groups[family]).tolist():
                if eid in selected:
                    continue
                initial, actions = episode_data(prepared, eid)
                offsets = rng.permutation(np.arange(0, len(actions) - 24, 5)).tolist()
                for offset in offsets:
                    reset_prefix(env, initial, actions, offset)
                    start = env._get_obs().copy()
                    for action in actions[offset : offset + 25]:
                        env.step(action)
                    goal, image = env._get_obs().copy(), env.render().copy()
                    if state_errors(start, goal)["native_success"]:
                        continue
                    index = len(tasks) + (54 if scope == "pilot" else 0)
                    name = f"{scope}-{index:03d}"
                    goal_path = output / (name + "-goal.png")
                    Image.fromarray(image).save(goal_path)
                    ep = prepared.manifest["episodes"][eid]
                    with prepared._open() as h:
                        stored = np.asarray(h["pixels"][ep["offset"] + offset + 25])
                        stored_start = np.asarray(
                            h["state"][ep["offset"] + offset], dtype=np.float64
                        )
                        stored_goal = np.asarray(
                            h["state"][ep["offset"] + offset + 25], dtype=np.float64
                        )
                    stored_path = output / (name + "-stored.png")
                    diff_path = output / (name + "-difference.png")
                    Image.fromarray(stored).save(stored_path)
                    difference = np.abs(
                        image.astype(np.int16) - stored.astype(np.int16)
                    )
                    Image.fromarray(difference.astype(np.uint8)).save(diff_path)
                    # Independently replay the identical prefix/25 commands; no postgoal command exists.
                    reset_prefix(env, initial, actions, offset)
                    for action in actions[offset : offset + 25]:
                        env.step(action)
                    reference = env._get_obs().copy()
                    if (
                        not np.array_equal(reference, goal)
                        or not state_errors(reference, goal)["native_success"]
                    ):
                        raise ValueError(
                            "Recorded-action reference failed exact goal replay"
                        )
                    reset_prefix(env, initial, actions, offset)
                    no_action = []
                    for block in range(10):
                        for _ in range(5):
                            env.step(np.zeros(2))
                        no_action.append(state_errors(env._get_obs(), goal))
                    task = {
                        "task_id": name,
                        "task_index": index,
                        "episode_id": eid,
                        "family_id": int(family),
                        "offset": int(offset),
                        "start_state": start.tolist(),
                        "goal_state": goal.tolist(),
                        "stored_start_state_error": state_errors(start, stored_start),
                        "stored_goal_state_error": state_errors(goal, stored_goal),
                        "T_displacement_px": float(
                            np.linalg.norm(start[2:4] - goal[2:4])
                        ),
                        "goal_image": goal_path.name,
                        "goal_image_sha256": sha256_file(goal_path),
                        "stored_image": stored_path.name,
                        "stored_image_sha256": sha256_file(stored_path),
                        "difference_image": diff_path.name,
                        "difference_sha256": sha256_file(diff_path),
                        "render_mae_uint8": float(difference.mean()),
                        "recorded_reference": {
                            "actions": 25,
                            "block5": state_errors(reference, goal),
                            "block10": None,
                            "block10_reason": "not-applicable-no-postgoal-actions",
                        },
                        "no_action_reference": {
                            "actions": 50,
                            "boundaries": no_action,
                            "final": no_action[-1],
                            "best": min(
                                no_action, key=lambda r: r["native_position_distance"]
                            ),
                            "best_rule": "minimum-native4D-position-distance-over10boundaries-earliest-tie",
                            "success_any": any(x["native_success"] for x in no_action),
                        },
                    }
                    tasks.append(task)
                    selected.add(eid)
                    found += 1
                    print(
                        "TASK_FROZEN",
                        name,
                        "episode",
                        eid,
                        "offset",
                        offset,
                        flush=True,
                    )
                    break
                if found == per_family:
                    break
            if found != per_family:
                raise ValueError(
                    f"Insufficient eligible validation tasks in family{family}"
                )
        scopes[scope] = tasks
    record = {
        "version": 1,
        "code_revision": revision,
        "recipe_digest": config.digest(),
        "assets_index_sha256": assets_sha256,
        "simulator": PIN,
        "source": prepared.manifest["source"],
        "action_bounds": bounds,
        "selection": "numpy-PCG64-per-scope-seed;sorted-family-manifest-order;episode-permutation;phase0-offset-permutation;reject-already-native-success",
        "scopes": scopes,
    }
    path = output / "tasks.json"
    write_json_new(path, record)
    return path


def main() -> None:
    from scripts.planning.artifacts import verify_evaluation_source

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "assets", "simulator-source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    verify_evaluation_source(args.code_revision)
    config = PlanningConfig.load(args.config)
    index = json.loads(args.assets.read_text())
    manifest_path = Path(index["manifest"])
    if sha256_file(manifest_path) != index["manifest_sha256"]:
        raise ValueError("Frozen family manifest changed")
    prepared = PreparedData(Path(index["hdf5"]), json.loads(manifest_path.read_text()))
    normalizer_path = args.assets.parent / "action-normalizer.json"
    if sha256_file(normalizer_path) != index["normalizer_sha256"]:
        raise ValueError("Frozen action normalizer changed")
    normalizer = ActionNormalizer.load(normalizer_path, index["normalizer_identity"])
    path = freeze_tasks(
        prepared,
        simulator_class(args.simulator_source),
        config,
        args.output,
        assets_sha256=sha256_file(args.assets),
        bounds=training_bounds(prepared, normalizer),
        revision=args.code_revision,
    )
    print("PLANNING_TASKS", path, sha256_file(path), flush=True)


if __name__ == "__main__":
    main()
