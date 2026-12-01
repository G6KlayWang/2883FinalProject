"""Summarize fixed short-horizon rules for six primary and three secondary runs."""

from pathlib import Path
import argparse
import json
import math

import numpy as np

from scripts.data.file_io import sha256_file, write_json_new
from scripts.planning.baseline import TRAINING_REVISION
from scripts.ranking.horizon_provenance import (
    EXTENSION_TRAINING_REVISION,
    verify_source,
)

PRIMARY_RUNS = ("A-seed0", "B-seed0", "C-seed0", "A-seed1", "B-seed1", "C-seed1")
SECONDARY_RUNS = ("A-seed0", "B-seed0", "C-seed0")
HORIZON_ORDER = (2, 1)
RULE_A_LIMIT = 6.4
RULE_B_LIMIT = 6.4
T_MOVED_EXPECTED = {"1": 22, "2": 29}


def _median(values):
    array = np.asarray(values, dtype=np.float64)
    if not len(array) or not np.isfinite(array).all():
        raise ValueError("Cannot summarize empty or nonfinite ranking values")
    return float(np.median(array))


def _validate_training_identity(
    report: dict, *, run_id: str, kind: str, update: int, revision: str
) -> None:
    identity = report.get("training_identity", {})
    if (
        identity.get("kind") != kind
        or identity.get("update") != update
        or identity.get("training_revision") != revision
        or report.get("training_revision") != revision
        or identity.get("checkpoint_sha256") != report.get("checkpoint_sha256")
    ):
        raise ValueError(f"Checkpoint kind/update/revision mismatch: {run_id}")
    if Path(report.get("checkpoint_path", "")).name != f"step-{update:06d}.pt":
        raise ValueError(f"Checkpoint path/update mismatch: {run_id}")

    if kind == "final-50000":
        training = identity.get("training", {})
        checkpoint_identity = training.get("training_identity", {})
        expected_checkpoint = report.get("checkpoint_sha256")
        if (
            training.get("training_revision") != revision
            or training.get("checkpoint_sha256") != expected_checkpoint
            or checkpoint_identity.get("recipe") != report.get("df_recipe_digest")
            or checkpoint_identity.get("run", {}).get("code_revision") != revision
            or checkpoint_identity.get("run", {}).get("run_id") != run_id
            or checkpoint_identity.get("run", {}).get("assets_index_sha256")
            != report.get("assets_index_sha256")
        ):
            raise ValueError(f"50k checkpoint training lineage mismatch: {run_id}")
        return

    extension = identity.get("extension_identity", {})
    checkpoint_identity = identity.get("checkpoint_training_identity", {})
    extension_run = checkpoint_identity.get("run", {})
    if (
        extension.get("update") != update
        or extension.get("checkpoint_sha256") != report.get("checkpoint_sha256")
        or not extension.get("parent_checkpoint_sha256")
        or not extension.get("extension_record_sha256")
        or not extension.get("extension_checkpoint_index_sha256")
        or checkpoint_identity.get("recipe") != report.get("df_recipe_digest")
        or extension_run.get("code_revision") != revision
        or extension_run.get("run_id") != run_id
        or extension_run.get("assets_index_sha256") != report.get("assets_index_sha256")
    ):
        raise ValueError(f"200k extension checkpoint lineage mismatch: {run_id}")


def _read_run(
    root: Path,
    run_id: str,
    code_revision: str,
    *,
    expected_kind: str,
    expected_update: int,
    training_revision: str,
):
    directory = root / run_id
    report_path = directory / "report.json"
    report = json.loads(report_path.read_text())
    if (
        report.get("status") != "completed"
        or report.get("run_id") != run_id
        or report.get("evaluation_code_revision") != code_revision
        or report.get("tasks") != 54
        or report.get("sample_calls") != 54
        or report.get("optimizer_updates") != 0
        or report.get("token5_check_passed") is not True
    ):
        raise ValueError(f"Run report failed completion checks: {run_id}")
    _validate_training_identity(
        report,
        run_id=run_id,
        kind=expected_kind,
        update=expected_update,
        revision=training_revision,
    )
    rows = []
    for task_id, expected_hash in report.get("task_report_sha256", {}).items():
        task_path = directory / (task_id + ".json")
        if sha256_file(task_path) != expected_hash:
            raise ValueError(f"Per-task report hash mismatch: {run_id}/{task_id}")
        row = json.loads(task_path.read_text())
        if row.get("run_id") != run_id or row.get("task_id") != task_id:
            raise ValueError(f"Per-task report identity mismatch: {run_id}/{task_id}")
        rows.append(row)
    task_indices = [row.get("task_index") for row in rows]
    task_ids = [row.get("task_id") for row in rows]
    if (
        len(rows) != 54
        or len(report["task_report_sha256"]) != 54
        or sorted(task_indices) != list(range(54))
        or len(set(task_ids)) != 54
    ):
        raise ValueError(f"Run has incomplete task coverage: {run_id}")
    return report, rows, sha256_file(report_path)


def _summarize_population(
    root: Path,
    run_ids: tuple[str, ...],
    code_revision: str,
    moved: dict,
    *,
    gate_population: bool,
    expected_kind: str,
    expected_update: int,
    training_revision: str,
):
    run_data = {}
    for run_id in run_ids:
        run_data[run_id] = _read_run(
            root,
            run_id,
            code_revision,
            expected_kind=expected_kind,
            expected_update=expected_update,
            training_revision=training_revision,
        )
    input_identities = {
        (
            record["candidate_index_sha256"],
            record["candidate_sha256"],
            record["tasks_sha256"],
            record["assets_index_sha256"],
            record["hdf5_sha256"],
            record["horizon_index_sha256"],
        )
        for record, _, _ in run_data.values()
    }
    if len(input_identities) != 1:
        raise ValueError("Runs do not share the same frozen inputs")
    task_populations = {
        tuple(
            sorted(
                (
                    row["task_id"],
                    row["task_index"],
                    row["episode_id"],
                    row["family_id"],
                    row["offset"],
                )
                for row in rows
            )
        )
        for _, rows, _ in run_data.values()
    }
    if len(task_populations) != 1:
        raise ValueError("Run reports do not use the same matched tasks")
    summaries = {}
    for horizon in (1, 2):
        all_rows = [row for _, rows, _ in run_data.values() for row in rows]
        ranks = [
            row["horizons"][str(horizon)]["expert_rank_predicted_recorded64"]
            for row in all_rows
        ]
        true_ranks = [
            row["horizons"][str(horizon)]["expert_rank_true_feature_recorded64"]
            for row in all_rows
        ]
        moved_ids = set(moved[str(horizon)]) if horizon in (1, 2) else set()
        moved_ranks = [
            row["horizons"][str(horizon)]["expert_rank_predicted_recorded64"]
            for row in all_rows
            if row["task_index"] in moved_ids
        ]
        expected_pairs = len(moved_ids) * len(run_ids)
        if len(moved_ranks) != expected_pairs:
            raise ValueError(
                f"T-moved horizon-{horizon} coverage differs: "
                f"{len(moved_ranks)} != {expected_pairs}"
            )
        per_run = {}
        for run_id, (_, rows, report_hash) in run_data.items():
            run_ranks = [
                row["horizons"][str(horizon)]["expert_rank_predicted_recorded64"]
                for row in rows
            ]
            run_true_ranks = [
                row["horizons"][str(horizon)]["expert_rank_true_feature_recorded64"]
                for row in rows
            ]
            run_moved = [
                row["horizons"][str(horizon)]["expert_rank_predicted_recorded64"]
                for row in rows
                if row["task_index"] in moved_ids
            ]
            run_correlations = [
                row["horizons"][str(horizon)]["correlations"]["recorded64"][
                    "predicted_vs_true_feature"
                ]
                for row in rows
            ]
            run_correlations = [
                value
                for value in run_correlations
                if value is not None and math.isfinite(value)
            ]
            run_b_ranks = [
                row["horizons"][str(horizon)][
                    "native_rank_predicted_best_to_five_goal_recorded64"
                ]
                for row in rows
            ]
            run_true_best_b_ranks = [
                row["horizons"][str(horizon)][
                    "native_rank_true_feature_best_to_five_goal_recorded64"
                ]
                for row in rows
            ]
            run_hold_noise = {
                label: sum(
                    row["horizons"][str(horizon)]["hold_and_noise"][label][
                        "farther_than_expert"
                    ]
                    for row in rows
                )
                for label in ("H", "N-0.1", "N-0.3", "N-1.0")
            }
            per_run[run_id] = {
                "report_sha256": report_hash,
                "checkpoint_sha256": run_data[run_id][0]["checkpoint_sha256"],
                "evaluation_gpu_uuid": run_data[run_id][0]["evaluation_gpu_uuid"],
                "evaluation_gpu_name": run_data[run_id][0]["evaluation_gpu_name"],
                "median_expert_rank": _median(run_ranks),
                "median_t_moved_expert_rank": _median(run_moved) if run_moved else None,
                "true_feature_rank1_count": int(
                    np.count_nonzero(np.asarray(run_true_ranks) == 1.0)
                ),
                "median_predicted_true_spearman": (
                    _median(run_correlations) if run_correlations else None
                ),
                "median_predicted_best_native_rank_to_five_goal": _median(run_b_ranks),
                "median_true_feature_best_native_rank_to_five_goal": _median(
                    run_true_best_b_ranks
                ),
                "hold_noise_farther_than_expert_counts": run_hold_noise,
            }
        rule_a = None
        rule_b_passes = None
        if gate_population:
            rule_a = {
                "all_tasks_median_le_6_4": _median(ranks) <= RULE_A_LIMIT,
                "t_moved_median_le_6_4": (
                    _median(moved_ranks) <= RULE_A_LIMIT if moved_ranks else None
                ),
            }
            rule_a["passes"] = (
                rule_a["all_tasks_median_le_6_4"]
                and rule_a["t_moved_median_le_6_4"] is True
            )
        b_ranks = [
            row["horizons"][str(horizon)][
                "native_rank_predicted_best_to_five_goal_recorded64"
            ]
            for row in all_rows
        ]
        true_best_b_ranks = [
            row["horizons"][str(horizon)][
                "native_rank_true_feature_best_to_five_goal_recorded64"
            ]
            for row in all_rows
        ]
        correlations = [
            row["horizons"][str(horizon)]["correlations"]["recorded64"][
                "predicted_vs_true_feature"
            ]
            for row in all_rows
        ]
        finite_correlations = [
            value
            for value in correlations
            if value is not None and math.isfinite(value)
        ]
        context_groups = {}
        for label, predicate in (
            ("1", lambda row: row["context_tokens"] == 1),
            ("2-4", lambda row: 2 <= row["context_tokens"] <= 4),
            ("5", lambda row: row["context_tokens"] == 5),
        ):
            group_ranks = [
                row["horizons"][str(horizon)]["expert_rank_predicted_recorded64"]
                for row in all_rows
                if predicate(row)
            ]
            context_groups[label] = {
                "pair_count": len(group_ranks),
                "median_expert_rank": _median(group_ranks) if group_ranks else None,
            }
        special_summary = {}
        for label in ("H", "N-0.1", "N-0.3", "N-1.0"):
            special = [
                row["horizons"][str(horizon)]["hold_and_noise"][label]
                for row in all_rows
            ]
            special_summary[label] = {
                "farther_than_expert_count": sum(
                    item["farther_than_expert"] for item in special
                ),
                "pair_count": len(special),
            }
        summaries[str(horizon)] = {
            "pair_count": len(ranks),
            "median_predicted_expert_rank": _median(ranks),
            "median_true_feature_expert_rank": _median(true_ranks),
            "true_feature_rank1_count": int(
                np.count_nonzero(np.asarray(true_ranks) == 1.0)
            ),
            "median_predicted_best_native_rank_to_five_goal": _median(b_ranks),
            "median_true_feature_best_native_rank_to_five_goal": _median(
                true_best_b_ranks
            ),
            "median_recorded64_predicted_true_spearman": (
                _median(finite_correlations) if finite_correlations else None
            ),
            "context_length": context_groups,
            "hold_and_noise": special_summary,
            "t_moved_task_count": len(moved_ids),
            "t_moved_pair_count": len(moved_ranks),
            "median_t_moved_predicted_expert_rank": (
                _median(moved_ranks) if moved_ranks else None
            ),
            "rule_a": rule_a,
            "rule_b_passes": (
                bool(rule_a["passes"] and _median(b_ranks) <= RULE_B_LIMIT)
                if gate_population
                else None
            ),
            "per_run": per_run,
        }
    return run_data, summaries


def summarize(
    primary_root: Path,
    secondary_root: Path,
    prepared: Path,
    output: Path,
    code_revision: str,
) -> dict:
    index = json.loads((prepared / "index.json").read_text())
    frames_path = prepared / index["frames_file"]
    if index.get("status") != "completed" or index.get("frames_sha256") != sha256_file(
        frames_path
    ):
        raise ValueError("Prepared horizon index/frame hash mismatch")
    moved = index.get("t_moved_task_indices", {})
    moved_counts_match = {
        key: len(moved.get(key, [])) for key in ("1", "2")
    } == T_MOVED_EXPECTED
    moved_ids_valid = all(
        len(set(moved.get(key, []))) == len(moved.get(key, []))
        and all(type(value) is int and 0 <= value < 54 for value in moved.get(key, []))
        for key in ("1", "2")
    )
    if not moved_counts_match or not moved_ids_valid:
        raise ValueError("T-moved stratification differs from fixed 22/29 task lists")
    prepared_index_sha256 = sha256_file(prepared / "index.json")
    primary, primary_summary = _summarize_population(
        primary_root,
        PRIMARY_RUNS,
        code_revision,
        moved,
        gate_population=True,
        expected_kind="final-50000",
        expected_update=50_000,
        training_revision=TRAINING_REVISION,
    )
    secondary, secondary_summary = _summarize_population(
        secondary_root,
        SECONDARY_RUNS,
        code_revision,
        moved,
        gate_population=False,
        expected_kind="extension-200000",
        expected_update=200_000,
        training_revision=EXTENSION_TRAINING_REVISION,
    )
    for run_id, (secondary_report, _, _) in secondary.items():
        parent_sha = (
            secondary_report.get("training_identity", {})
            .get("extension_identity", {})
            .get("parent_checkpoint_sha256")
        )
        if parent_sha != primary[run_id][0].get("checkpoint_sha256"):
            raise ValueError(
                f"200k extension is not descended from its matching 50k checkpoint: {run_id}"
            )
    primary_inputs = next(
        iter(
            {
                (
                    report["candidate_index_sha256"],
                    report["candidate_sha256"],
                    report["tasks_sha256"],
                    report["assets_index_sha256"],
                    report["hdf5_sha256"],
                    report["horizon_index_sha256"],
                )
                for report, _, _ in primary.values()
            }
        )
    )
    secondary_inputs = next(
        iter(
            {
                (
                    report["candidate_index_sha256"],
                    report["candidate_sha256"],
                    report["tasks_sha256"],
                    report["assets_index_sha256"],
                    report["hdf5_sha256"],
                    report["horizon_index_sha256"],
                )
                for report, _, _ in secondary.values()
            }
        )
    )
    if primary_inputs != secondary_inputs:
        raise ValueError("Primary and secondary runs do not share frozen inputs")
    if primary_inputs[-1] != prepared_index_sha256:
        raise ValueError("Run reports refer to a different horizon-preparation index")
    paired = {}
    for horizon in (1, 2):
        rows_by_run = {
            run_id: {row["task_id"]: row for row in value[1]}
            for run_id, value in primary.items()
        }
        differences = []
        for task_id in rows_by_run["A-seed0"]:
            if any(
                task_id not in rows_by_run[run_id]
                for run_id in ("A-seed1", "B-seed0", "B-seed1")
            ):
                raise ValueError("Paired A/B task populations differ")
            mean_a = np.mean(
                [
                    rows_by_run[f"A-seed{seed}"][task_id]["horizons"][str(horizon)][
                        "expert_rank_predicted_recorded64"
                    ]
                    for seed in (0, 1)
                ]
            )
            mean_b = np.mean(
                [
                    rows_by_run[f"B-seed{seed}"][task_id]["horizons"][str(horizon)][
                        "expert_rank_predicted_recorded64"
                    ]
                    for seed in (0, 1)
                ]
            )
            differences.append(float(mean_a - mean_b))
        paired[str(horizon)] = {
            "per_task_seed_averaged_A_minus_B_rank_median": _median(differences),
            "A_better_task_count": int(np.count_nonzero(np.asarray(differences) < 0)),
            "B_better_task_count": int(np.count_nonzero(np.asarray(differences) > 0)),
            "ties": int(np.count_nonzero(np.asarray(differences) == 0)),
        }
    results = {
        "status": "completed",
        "code_revision": code_revision,
        "primary_run_ids": list(PRIMARY_RUNS),
        "secondary_run_ids": list(SECONDARY_RUNS),
        "prepared_index_sha256": prepared_index_sha256,
        "rule_a_limit": RULE_A_LIMIT,
        "rule_b_limit": RULE_B_LIMIT,
        "horizon_order": list(HORIZON_ORDER),
        "primary_50k": {
            "gate_population": "six 50k models only",
            "horizons": primary_summary,
        },
        "secondary_200k_seed0": {
            "separate_non_gate_population": True,
            "horizons": secondary_summary,
        },
        "paired_arm_descriptions_by_horizon": paired,
        "interpretation": "exploratory validation-split ranking; no causal or planning success claim",
    }
    write_json_new(output, results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-runs", type=Path, required=True)
    parser.add_argument("--secondary-runs", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    verify_source(args.code_revision)
    if args.output.exists():
        raise FileExistsError("Summary output must be fresh")
    result = summarize(
        args.primary_runs,
        args.secondary_runs,
        args.prepared,
        args.output,
        args.code_revision,
    )
    print("SHORT_HORIZON_SUMMARY", json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
