"""Summarize the fixed RANKING-003 repeated-noise readouts."""

from pathlib import Path
import argparse
import json

import numpy as np

from scripts.data.file_io import sha256_file, write_json_new
from scripts.planning.baseline import TRAINING_REVISION
from scripts.ranking.evaluate import _rank, _spearman
from scripts.ranking.horizon_provenance import (
    EXTENSION_TRAINING_REVISION,
    verify_source,
)
from scripts.ranking.horizon_summarize import _validate_training_identity

PRIMARY_RUNS = ("A-seed0", "B-seed0", "C-seed0", "A-seed1", "B-seed1", "C-seed1")
SECONDARY_RUNS = ("A-seed0", "B-seed0", "C-seed0")
HORIZONS = (1, 2, 5)
AVERAGE_COUNTS = (2, 4, 8)
DRAW_COUNT = 8
TASK_COUNT = 54
RECORDED_COUNT = 64
RANK_LIMIT = 6.4
TRIAGE_ORDER = (2, 1, 5)
T_MOVED_COUNTS = {1: 22, 2: 29}


def _median(values: list[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    if not len(array) or not np.isfinite(array).all():
        raise ValueError("Cannot summarize empty or nonfinite values")
    return float(np.median(array))


def _read_run(root: Path, run_id: str, code_revision: str, update: int):
    directory = root / run_id
    report_path = directory / "report.json"
    report = json.loads(report_path.read_text())
    kind = "final-50000" if update == 50_000 else "extension-200000"
    training_revision = (
        TRAINING_REVISION if update == 50_000 else EXTENSION_TRAINING_REVISION
    )
    if (
        report.get("status") != "completed"
        or report.get("run_id") != run_id
        or report.get("evaluation_code_revision") != code_revision
        or report.get("tasks") != TASK_COUNT
        or report.get("sample_calls") != TASK_COUNT * DRAW_COUNT
        or report.get("draws_per_task") != DRAW_COUNT
        or report.get("optimizer_updates") != 0
        or report.get("draw0_check_passed") is not True
        or report.get("draw0_all_horizons_check_passed") is not True
    ):
        raise ValueError(f"Incomplete noise-repeat report: {run_id}")
    _validate_training_identity(
        report,
        run_id=run_id,
        kind=kind,
        update=update,
        revision=training_revision,
    )
    hashes = report.get("task_report_sha256", {})
    if len(hashes) != TASK_COUNT:
        raise ValueError(f"Noise-repeat task hash coverage is incomplete: {run_id}")
    rows = []
    for task_id, expected_hash in hashes.items():
        task_path = directory / f"{task_id}.json"
        if sha256_file(task_path) != expected_hash:
            raise ValueError(f"Per-task report hash mismatch: {run_id}/{task_id}")
        row = json.loads(task_path.read_text())
        checks = row.get("draw0_reference_checks_by_horizon", {})
        if (
            row.get("run_id") != run_id
            or row.get("task_id") != task_id
            or not row.get("draw0_reference_check", {}).get("passed")
            or set(checks) != {"1", "2", "5"}
            or not all(check.get("passed") for check in checks.values())
        ):
            raise ValueError(f"Per-task report identity/check failed: {run_id}/{task_id}")
        rows.append(row)
    if (
        len(rows) != TASK_COUNT
        or sorted(row.get("task_index", -1) for row in rows) != list(range(TASK_COUNT))
        or len({row["task_id"] for row in rows}) != TASK_COUNT
    ):
        raise ValueError(f"Noise-repeat task coverage is invalid: {run_id}")
    return report, rows, sha256_file(report_path)


def _validate_shared_inputs(run_data: dict) -> tuple:
    inputs = {
        (
            report["candidate_index_sha256"],
            report["candidate_sha256"],
            report["tasks_sha256"],
            report["assets_index_sha256"],
            report["hdf5_sha256"],
            report["horizon_index_sha256"],
            report["horizon_preparation_revision"],
            report["simulator_source"],
        )
        for report, _, _ in run_data.values()
    }
    if len(inputs) != 1:
        raise ValueError("Noise-repeat runs do not share frozen inputs")
    populations = {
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
    if len(populations) != 1:
        raise ValueError("Noise-repeat runs do not share the same task population")
    return next(iter(inputs))


def _distance_ranks(scores: np.ndarray) -> float:
    if scores.shape != (DRAW_COUNT, 68) or not np.isfinite(scores).all():
        raise ValueError("Expected finite distance matrix with shape (8,68)")
    return _rank(scores[:, :RECORDED_COUNT].mean(axis=0), 0)


def _rank_correlation(
    first: np.ndarray, second: np.ndarray, count: int
) -> float | None:
    return _spearman(first[:count], second[:count])


def _variance_summary(run_data: dict, horizon: int) -> dict:
    records = [
        row["horizons"][str(horizon)]["variance_split"]
        for _, rows, _ in run_data.values()
        for row in rows
    ]
    result = {"task_model_pairs": len(records), "null_ratio_pairs": 0}
    for key in (
        "candidate_mean_variance",
        "draw_mean_variance",
        "residual_variance",
        "candidate_signal_variance",
    ):
        result["median_" + key] = _median([record[key] for record in records])
    for key in ("rho_1", "rho_8"):
        values = [record[key] for record in records if record[key] is not None]
        result["median_" + key] = _median(values) if values else None
        result["null_" + key + "_count"] = len(records) - len(values)
    result["null_ratio_pairs"] = sum(
        record["rho_1"] is None or record["rho_8"] is None for record in records
    )
    result["interpretation"] = "finite-fixed-pool-ordering-repeatability;not-action-accuracy"
    return result


def _summarize_horizon(run_data: dict, horizon: int) -> dict:
    per_run = {}
    all_single_draw_ranks = [[] for _ in range(DRAW_COUNT)]
    all_pair_correlations = {"recorded64": [], "all68": []}
    all_average_ranks = {count: {"mean_distance": [], "distance_of_mean_feature": []}
                         for count in AVERAGE_COUNTS}
    all_moved_ranks = []
    picked_physical_ranks = []
    moved_task_indices = set()
    null_pair_correlations = {"recorded64": 0, "all68": 0}

    for run_id, (report, rows, report_hash) in run_data.items():
        single_draw_ranks = [[] for _ in range(DRAW_COUNT)]
        pair_correlations = {"recorded64": [], "all68": []}
        averages = {
            count: {"mean_distance": [], "distance_of_mean_feature": []}
            for count in AVERAGE_COUNTS
        }
        moved_ranks = []
        model_pick_ranks = []
        moved_count = sum(
            bool(row["T_moved_over_1px"].get(str(horizon))) for row in rows
        )
        expected_moved = T_MOVED_COUNTS.get(horizon)
        if expected_moved is not None and moved_count != expected_moved:
            raise ValueError(
                f"Frozen T-moved count differs for {run_id}, horizon {horizon}: "
                f"{moved_count} != {expected_moved}"
            )
        for row in rows:
            data = row["horizons"][str(horizon)]
            distances = np.asarray(data["single_draw_distances"], dtype=np.float64)
            if distances.shape != (DRAW_COUNT, 68) or not np.isfinite(distances).all():
                raise ValueError(f"Invalid single-draw distances: {run_id}/{row['task_id']}")
            for draw in range(DRAW_COUNT):
                single_draw_ranks[draw].append(
                    _rank(distances[draw, :RECORDED_COUNT], 0)
                )
            for first in range(DRAW_COUNT):
                for second in range(first + 1, DRAW_COUNT):
                    for population, count in (("recorded64", 64), ("all68", 68)):
                        correlation = _rank_correlation(
                            distances[first], distances[second], count
                        )
                        if correlation is not None and np.isfinite(correlation):
                            pair_correlations[population].append(correlation)
                        else:
                            null_pair_correlations[population] += 1
            for count in AVERAGE_COUNTS:
                averaged = data["averaged_distances"][str(count)]
                for key in ("mean_distance", "distance_of_mean_feature"):
                    scores = np.asarray(averaged[key], dtype=np.float64)
                    if scores.shape != (68,) or not np.isfinite(scores).all():
                        raise ValueError(f"Invalid averaged score: {run_id}/{row['task_id']}")
                    averages[count][key].append(_rank(scores[:RECORDED_COUNT], 0))
            if row["T_moved_over_1px"].get(str(horizon)):
                moved_ranks.append(_distance_ranks(distances))
                moved_task_indices.add(row["task_index"])
            mean_scores = np.asarray(
                data["averaged_distances"]["8"]["mean_distance"],
                dtype=np.float64,
            )
            metric_name = (
                "physical_to_five_block_goal"
                if horizon == 5
                else "physical_to_horizon_goal"
            )
            physical = np.asarray(
                [
                    entry[metric_name]["native_position_distance"]
                    for entry in data["physical_candidates"][1:RECORDED_COUNT]
                ],
                dtype=np.float64,
            )
            selected_distractor = int(
                np.argmin(mean_scores[1:RECORDED_COUNT])
            )
            model_pick_ranks.append(_rank(physical, selected_distractor))

        for draw in range(DRAW_COUNT):
            all_single_draw_ranks[draw].extend(single_draw_ranks[draw])
        for population in all_pair_correlations:
            all_pair_correlations[population].extend(pair_correlations[population])
        for count in AVERAGE_COUNTS:
            for key in averages[count]:
                all_average_ranks[count][key].extend(averages[count][key])
        all_moved_ranks.extend(moved_ranks)
        picked_physical_ranks.extend(model_pick_ranks)
        per_run[run_id] = {
            "report_sha256": report_hash,
            "checkpoint_sha256": report["checkpoint_sha256"],
            "evaluation_gpu_uuid": report["evaluation_gpu_uuid"],
            "evaluation_gpu_name": report["evaluation_gpu_name"],
            "single_draw_median_expert_rank": [
                _median(values) for values in single_draw_ranks
            ],
            "median_pairwise_draw_rank_correlation": {
                population: _median(values) if values else None
                for population, values in pair_correlations.items()
            },
            "averaged_median_expert_rank": {
                str(count): {
                    key: _median(values) for key, values in averages[count].items()
                }
                for count in AVERAGE_COUNTS
            },
            "median_t_moved_expert_rank": (
                _median(moved_ranks) if moved_ranks else None
            ),
            "median_physical_rank_of_8draw_best_distractor": (
                _median(model_pick_ranks) if model_pick_ranks else None
            ),
            "variance_split": _variance_summary({run_id: (report, rows, report_hash)}, horizon),
        }

    t_moved_expected = T_MOVED_COUNTS.get(horizon)
    if t_moved_expected is not None and len(moved_task_indices) != t_moved_expected:
        raise ValueError(
            f"Frozen T-moved task count differs at horizon {horizon}: "
            f"{len(moved_task_indices)} != {t_moved_expected}"
        )
    return {
        "task_model_pairs": sum(len(rows) for _, rows, _ in run_data.values()),
        "single_draw_median_expert_rank": [
            _median(values) for values in all_single_draw_ranks
        ],
        "median_pairwise_draw_rank_correlation": {
            population: _median(values) if values else None
            for population, values in all_pair_correlations.items()
        },
        "undefined_pairwise_draw_correlations": null_pair_correlations,
        "averaged_median_expert_rank": {
            str(count): {
                key: _median(values) for key, values in all_average_ranks[count].items()
            }
            for count in AVERAGE_COUNTS
        },
        "median_t_moved_expert_rank": (
            _median(all_moved_ranks) if all_moved_ranks else None
        ),
        "t_moved_task_count": len(moved_task_indices),
        "median_physical_rank_of_8draw_best_distractor": (
            _median(picked_physical_ranks) if picked_physical_ranks else None
        ),
        "variance_split": _variance_summary(run_data, horizon),
        "per_run": per_run,
    }


def summarize(
    primary_root: Path,
    secondary_root: Path,
    prepared: Path,
    output: Path,
    code_revision: str,
) -> dict:
    if output.exists():
        raise FileExistsError("Noise-repeat summary output must be fresh")
    index_path = prepared / "index.json"
    index = json.loads(index_path.read_text())
    frames = prepared / index["frames_file"]
    if (
        index.get("status") != "completed"
        or index.get("frames_sha256") != sha256_file(frames)
        or index.get("t_moved_counts") != {"1": 22, "2": 29}
    ):
        raise ValueError("Frozen RANKING-002 preparation identity mismatch")

    primary = {
        run_id: _read_run(primary_root, run_id, code_revision, 50_000)
        for run_id in PRIMARY_RUNS
    }
    secondary = {
        run_id: _read_run(secondary_root, run_id, code_revision, 200_000)
        for run_id in SECONDARY_RUNS
    }
    for run_id in SECONDARY_RUNS:
        parent_sha = secondary[run_id][0]["training_identity"][
            "extension_identity"
        ]["parent_checkpoint_sha256"]
        primary_sha = primary[run_id][0]["checkpoint_sha256"]
        if parent_sha != primary_sha:
            raise ValueError(
                f"200k checkpoint parent differs from matching 50k report: {run_id}"
            )
    shared_primary = _validate_shared_inputs(primary)
    shared_secondary = _validate_shared_inputs(secondary)
    if shared_primary != shared_secondary:
        raise ValueError("50k and 200k reports do not share frozen candidate/task inputs")

    primary_summaries = {
        str(horizon): _summarize_horizon(primary, horizon) for horizon in HORIZONS
    }
    secondary_summaries = {
        str(horizon): _summarize_horizon(secondary, horizon) for horizon in HORIZONS
    }
    triage_medians = {
        str(horizon): primary_summaries[str(horizon)][
            "averaged_median_expert_rank"
        ]["8"]["mean_distance"]
        for horizon in TRIAGE_ORDER
    }
    single_ranges = {
        str(horizon): [
            min(primary_summaries[str(horizon)]["single_draw_median_expert_rank"]),
            max(primary_summaries[str(horizon)]["single_draw_median_expert_rank"]),
        ]
        for horizon in TRIAGE_ORDER
    }
    recovered_horizons = [
        horizon for horizon in TRIAGE_ORDER if triage_medians[str(horizon)] <= RANK_LIMIT
    ]
    within_every_single_draw_range = all(
        single_ranges[str(horizon)][0]
        <= triage_medians[str(horizon)]
        <= single_ranges[str(horizon)][1]
        for horizon in TRIAGE_ORDER
    )
    if recovered_horizons:
        triage = {
            "outcome": "eight-draw-score-averaging-reached-rank-threshold",
            "horizons_in_protocol_order_reaching_6_4": recovered_horizons,
            "interpretation": (
                "Averaging improved the expert rank on this fixed pool to the threshold; "
                "this does not establish that sampler noise was the only cause."
            ),
        }
    elif within_every_single_draw_range:
        triage = {
            "outcome": "eight-draw-score-averaging-did-not-recover-ranking",
            "horizons_in_protocol_order_reaching_6_4": [],
            "interpretation": (
                "Averaging eight draws did not recover the ranking; sampler noise remains "
                "possible as a contributor and is not excluded."
            ),
        }
    else:
        triage = {
            "outcome": "between-single-draw-and-eight-draw-readouts",
            "horizons_in_protocol_order_reaching_6_4": [],
            "interpretation": "Report the trend from one to eight draws; no causal claim.",
        }

    report = {
        "status": "completed",
        "evaluation_code_revision": code_revision,
        "protocol_sha256": "99b1feefd48451f13f1d97fe8da5927026961b0b0355c09634068a24971f386d",
        "protocol_addendum_sha256": "28009aac16ac0c918d3dfe0e1dbf3fae84122b84d8d5f705ec4b1a6118bd3b55",
        "prepared_index_sha256": sha256_file(index_path),
        "prepared_frames_sha256": index["frames_sha256"],
        "primary_run_reports": {
            key: value[2] for key, value in primary.items()
        },
        "secondary_run_reports": {
            key: value[2] for key, value in secondary.items()
        },
        "primary": primary_summaries,
        "secondary_200k_seed0_separate": secondary_summaries,
        "triage": {
            "rank_limit": RANK_LIMIT,
            "horizon_order": list(TRIAGE_ORDER),
            "eight_draw_mean_distance_medians": triage_medians,
            "eight_single_draw_median_ranges": single_ranges,
            **triage,
        },
        "variance_scope": "per-model finite fixed pool; rho summaries are dimensionless medians",
        "distance_of_mean_feature_is_descriptive": True,
        "optimizer_updates": 0,
    }
    write_json_new(output, report)
    return report


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--primary-runs", type=Path, required=True)
    result.add_argument("--secondary-runs", type=Path, required=True)
    result.add_argument("--prepared", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--code-revision", required=True)
    return result


def main() -> None:
    args = parser().parse_args()
    for name in ("primary_runs", "secondary_runs", "prepared", "output"):
        setattr(args, name, getattr(args, name).resolve())
    verify_source(args.code_revision)
    report = summarize(
        args.primary_runs,
        args.secondary_runs,
        args.prepared,
        args.output,
        args.code_revision,
    )
    print("NOISE_REPEAT_SUMMARY", json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
