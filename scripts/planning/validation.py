"""Small metadata checks for frozen tasks and the six-model engineering pilot."""

from pathlib import Path
from collections import Counter
import json
import numpy as np
from scripts.data.file_io import sha256_file
from scripts.df.runtime import RUN_IDS
from scripts.planning.simulator import PIN, state_errors


def validate_tasks(
    record: dict, prepared, config, *, assets_sha256: str, revision: str, normalizer
) -> None:
    if (
        record.get("version") != 1
        or record["code_revision"] != revision
        or record["recipe_digest"] != config.digest()
        or record["assets_index_sha256"] != assets_sha256
        or record["source"] != prepared.manifest["source"]
        or record["simulator"] != PIN
        or set(record["scopes"]) != {"pilot", "matched"}
    ):
        raise ValueError("Frozen task source/recipe/assets/simulator mismatch")
    bounds = record["action_bounds"]
    low, high = np.asarray(bounds["min"]), np.asarray(bounds["max"])
    if (
        low.shape != (2,)
        or high.shape != (2,)
        or not np.isfinite([low, high]).all()
        or not (low < high).all()
        or bounds["normalizer_digest"] != normalizer.digest
        or bounds["row_digest"] != normalizer.identity["row_digest"]
        or bounds["count"] != normalizer.count
        or bounds["split"] != "train"
    ):
        raise ValueError(
            "Task clipping bounds do not bind shared train-only action population"
        )
    families = {
        g["family_id"]: set(g["episode_ids"]) for g in prepared.manifest["families"]
    }
    seen_episodes, seen_ids, seen_indices = set(), set(), set()
    for scope, per_family in (("matched", 6), ("pilot", 1)):
        tasks = record["scopes"][scope]
        counts = Counter(t["family_id"] for t in tasks)
        if counts != {
            f: per_family for f in prepared.manifest["family_splits"]["validation"]
        }:
            raise ValueError(
                "Task populations must cover exactly nine validation families"
            )
        for task in tasks:
            eid, family, offset = task["episode_id"], task["family_id"], task["offset"]
            if (
                type(eid) is not int
                or eid in seen_episodes
                or task["task_id"] in seen_ids
                or task["task_index"] in seen_indices
                or eid not in prepared.manifest["splits"]["validation"]
                or eid not in families[family]
                or type(offset) is not int
                or offset < 0
                or offset % 5
                or offset + 25 >= prepared.manifest["episodes"][eid]["length"]
            ):
                raise ValueError("Duplicate/nonvalidation/misaligned planning task")
            start, goal = np.asarray(task["start_state"]), np.asarray(
                task["goal_state"]
            )
            if (
                start.shape != (7,)
                or goal.shape != (7,)
                or not np.isfinite([start, goal]).all()
                or state_errors(start, goal)["native_success"]
                or not task["recorded_reference"]["block5"]["native_success"]
            ):
                raise ValueError("Invalid/already-solved/unreachable visual task")
            seen_episodes.add(eid)
            seen_ids.add(task["task_id"])
            seen_indices.add(task["task_index"])


def goal_image_path(directory: Path, task: dict) -> Path:
    path = directory / task["goal_image"]
    if (
        path.parent.resolve() != directory.resolve()
        or sha256_file(path) != task["goal_image_sha256"]
    ):
        raise ValueError("Frozen rendered goal image changed or escaped task directory")
    return path


def pilot_summary(
    directory: Path, *, task_sha256: str, assets_sha256: str, revision: str, config
) -> dict:
    reports = []
    hashes, exit_hashes = {}, {}
    for run_id in RUN_IDS:
        path = directory / run_id / "report.json"
        record = json.loads(path.read_text())
        if (
            record["status"] != "completed"
            or record["scope"] != "pilot"
            or record["tasks"] != 9
            or record["run_id"] != run_id
            or record["tasks_sha256"] != task_sha256
            or record["assets_index_sha256"] != assets_sha256
            or record["code_revision"] != revision
            or record["planning_recipe_digest"] != config.digest()
            or record["guidance_sanity"] is not True
            or record["action_components"] != 900
            or type(record["clipped_components"]) is not int
            or not 0 <= record["clipped_components"] <= 900
            or not np.isfinite(record["matched_estimate_seconds"])
            or record["matched_estimate_seconds"] <= 0
        ):
            raise ValueError(
                "Matched evaluation requires all six compatible finite pilot reports"
            )
        exit_path = directory / "exits" / (run_id + ".json")
        if not exit_path.is_file():
            raise ValueError(
                "Matched evaluation requires each actual pilot exit receipt"
            )
        exited = json.loads(exit_path.read_text())
        if (
            exited.get("run_id") != run_id
            or exited.get("exit_code") != 0
            or exited.get("gpu_uuid") != record["evaluation_gpu_uuid"]
        ):
            raise ValueError("Pilot exit receipt is failed or mismatched")
        exit_hashes[run_id] = sha256_file(exit_path)
        reports.append(record)
        hashes[run_id] = sha256_file(path)
    clipped = sum(r["clipped_components"] for r in reports)
    total = sum(r["action_components"] for r in reports)
    fraction = clipped / total
    too_slow = [
        r["run_id"]
        for r in reports
        if r["matched_estimate_seconds"] > config.matched_estimate_limit_seconds
    ]
    if fraction > config.maximum_clip_fraction or too_slow:
        raise ValueError(
            f"Pilot resource/clipping blocker: pooled_clip={fraction}, slow_estimates={too_slow}; report to orchestrator, no retuning"
        )
    return {
        "pilot_report_sha256": hashes,
        "pilot_exit_sha256": exit_hashes,
        "pooled_clip_fraction": fraction,
        "matched_estimates_seconds": {
            r["run_id"]: r["matched_estimate_seconds"] for r in reports
        },
        "criteria": "finite/nonzero-gradient/same-noise-effect;pooled-clip<=0.5;54task-estimate<=3600s;no-success-or-distance-improvement-gate",
    }
