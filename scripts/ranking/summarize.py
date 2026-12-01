"""Validate six ranking exits and apply the preregistered median-rank triage."""

from pathlib import Path
import argparse
import json
import math

from scripts.data.file_io import sha256_file, write_json_new
from scripts.df.runtime import RUN_IDS
from scripts.ranking.evaluate import _rank_summary


TRIAGE_MEDIAN_THRESHOLD = 6.4


def triage_authorizes_cem(pooled_median: float) -> bool:
    if not math.isfinite(pooled_median):
        raise ValueError("Pooled median rank must be finite")
    return pooled_median <= TRIAGE_MEDIAN_THRESHOLD


def summarize_runs(runs_root: Path, output: Path, *, code_revision: str) -> dict:
    records = []
    rank_rows = []
    candidate_sha256 = None
    candidate_index_sha256 = None
    tasks_sha256 = None
    for run_id in RUN_IDS:
        run_directory = runs_root / run_id
        report_path = run_directory / "report.json"
        exit_path = runs_root / "exits" / (run_id + ".json")
        report = json.loads(report_path.read_text())
        exit_record = json.loads(exit_path.read_text())
        report_sha256 = sha256_file(report_path)
        if (
            report.get("status") != "completed"
            or report.get("run_id") != run_id
            or report.get("code_revision") != code_revision
            or report.get("tasks") != 54
            or report.get("sample_calls") != 54
            or report.get("candidate_sequences_scored") != 54 * 68
            or report.get("expert_exact_goal_replays") != 54
            or report.get("start_state_matches") is not True
            or report.get("exact_start_state_matches") != 54
            or report.get("all_scores_finite") is not True
            or report.get("optimizer_updates") != 0
            or exit_record.get("run_id") != run_id
            or exit_record.get("exit_code") != 0
            or exit_record.get("report_sha256") != report_sha256
            or exit_record.get("candidate_sha256") != report.get("candidate_sha256")
        ):
            raise ValueError(f"Ranking report/exit failed identity checks: {run_id}")
        if candidate_sha256 is None:
            candidate_sha256 = report["candidate_sha256"]
            candidate_index_sha256 = report["candidate_index_sha256"]
            tasks_sha256 = report["tasks_sha256"]
        elif (
            report["candidate_sha256"] != candidate_sha256
            or report["candidate_index_sha256"] != candidate_index_sha256
            or report["tasks_sha256"] != tasks_sha256
        ):
            raise ValueError("Six ranking runs do not share frozen candidates/tasks")
        ranks = []
        for task_id, task_sha256 in report["task_report_sha256"].items():
            task_path = run_directory / (task_id + ".json")
            if sha256_file(task_path) != task_sha256:
                raise ValueError(f"Task report hash mismatch: {run_id}/{task_id}")
            task = json.loads(task_path.read_text())
            if (
                task.get("task_id") != task_id
                or task.get("run_id") != run_id
                or not 1 <= task.get("expert_rank_predicted_recorded64", 0) <= 64
            ):
                raise ValueError(f"Invalid task ranking record: {run_id}/{task_id}")
            ranks.append(task["expert_rank_predicted_recorded64"])
            rank_rows.append(task)
        if len(ranks) != 54:
            raise ValueError(f"Incomplete per-task ranking reports: {run_id}")
        records.append(
            {
                "run_id": run_id,
                "report_sha256": report_sha256,
                "exit_sha256": sha256_file(exit_path),
                "expert_rank_summary": report["expert_rank_summary"],
                "context_length_summary": report["context_length_summary"],
            }
        )

    if len(rank_rows) != 324:
        raise ValueError("Pooled ranking requires exactly324 model-task pairs")
    pooled = _rank_summary(rank_rows)
    return {
        "status": "completed",
        "code_revision": code_revision,
        "run_ids": list(RUN_IDS),
        "candidate_sha256": candidate_sha256,
        "candidate_index_sha256": candidate_index_sha256,
        "tasks_sha256": tasks_sha256,
        "model_runs": records,
        "pooled_expert_rank_summary_324_pairs": pooled,
        "pooled_context_length_summary": {
            "1": _rank_summary(
                [row for row in rank_rows if row["context_tokens"] == 1]
            ),
            "2-4": _rank_summary(
                [row for row in rank_rows if 2 <= row["context_tokens"] <= 4]
            ),
            "5": _rank_summary(
                [row for row in rank_rows if row["context_tokens"] == 5]
            ),
        },
        "triage_threshold": TRIAGE_MEDIAN_THRESHOLD,
        "pooled_median_expert_rank": pooled["median"],
        "step2_cem_run_authorized": triage_authorizes_cem(pooled["median"]),
        "triage_interpretation": "resource-allocation-rule-only;not-causal-evidence",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Summary output must be fresh")
    result = summarize_runs(
        args.runs_root, args.output, code_revision=args.code_revision
    )
    write_json_new(args.output, result)
    print("RANKING_SUMMARY", json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
