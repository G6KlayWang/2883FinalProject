"""Summarize six final LEWM evaluations and audit frozen encoder-only DF parity."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile

import numpy as np

from scripts.data.file_io import sha256_file, write_json_new
from scripts.encoders.selector import score_distractor_selection
from scripts.lewm.config import RUN_IDS, recipe_digest
from scripts.lewm.evaluate import RANKING_INPUT_HASHES
from scripts.lewm.evaluation_provenance import TRAINING_REVISION
from scripts.ranking.evaluate import _rank, _spearman

EVALUATION_REVISION = "38e2ac021f1d835fae22ecff2157e47ebc41bb19"
RTOL, ATOL = 1e-5, 1e-7
HORIZONS = (1, 2, 5)
POSE_HORIZONS = (1, 2, 4, 8)
IDENTITY_KEYS = ("task_id", "task_index", "episode_id", "family_id", "offset", "run_id")
PHYSICAL_KEYS = ("native_position_distance", "T_position_px", "T_angle_rad", "pusher_position_px")


def verify_source(revision):
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    changed = set(subprocess.check_output(
        ["git", "diff", "--name-only", EVALUATION_REVISION + "...HEAD"], text=True
    ).splitlines())
    expected = {"scripts/lewm/summarize.py", "scripts/lewm/tests/test_summary.py"}
    if head != revision or changed != expected or subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all"], text=True
    ).strip():
        raise ValueError("Summary requires its clean reviewed checkout and exact two-file delta")


class JsonInputs:
    """Read hash-bound JSON files or individual tar members without extraction."""

    def __init__(self):
        self.archives = {}
        self.evidence = {}

    def close(self):
        for archive in self.archives.values():
            archive.close()

    def read(self, spec):
        path = Path(spec["path"]).resolve()
        member = spec.get("member")
        if member is not None:
            if path not in self.archives:
                if sha256_file(path) != spec["archive_sha256"]:
                    raise ValueError("DF reference archive hash changed")
                self.archives[path] = tarfile.open(path, "r:gz")
            elif self.evidence.get(str(path)) != spec["archive_sha256"]:
                raise ValueError("Conflicting DF reference archive hash")
            self.evidence[str(path)] = spec["archive_sha256"]
            info = self.archives[path].getmember(member)
            if not info.isfile():
                raise ValueError("Reference member must be a regular JSON file")
            data = self.archives[path].extractfile(info).read()
            key = str(path) + "::" + member
        else:
            data = path.read_bytes()
            key = str(path)
        digest = hashlib.sha256(data).hexdigest()
        if digest != spec["sha256"]:
            raise ValueError("JSON input hash mismatch: " + key)
        self.evidence[key] = digest
        return json.loads(data)

    def sibling(self, spec, name, digest):
        result = dict(spec)
        result["sha256"] = digest
        if "member" in spec:
            result["member"] = str(PurePosixPath(spec["member"]).parent / name)
        else:
            result["path"] = str(Path(spec["path"]).parent / name)
        return self.read(result)


class ParityAudit:
    """Report all fixed-tolerance and exact comparisons, without changing tolerances."""

    def __init__(self):
        self.fields = {}

    def compare(self, field, actual, reference, *, exact=False):
        record = self.fields.setdefault(field, {
            "comparisons": 0, "failures": 0,
            "max_absolute_difference": 0.0, "max_relative_difference": 0.0,
            "exact": exact,
        })
        if record["exact"] != exact:
            raise ValueError("Parity field comparison policy changed")
        if isinstance(actual, dict) or isinstance(reference, dict):
            if not isinstance(actual, dict) or not isinstance(reference, dict) or actual.keys() != reference.keys():
                record["comparisons"] += 1
                record["failures"] += 1
                return
            for key in actual:
                self.compare(field + "." + key, actual[key], reference[key],
                             exact=exact or key in ("rows", "visible_rows", "windows", "tasks"))
            return
        if isinstance(actual, (list, tuple)) or isinstance(reference, (list, tuple)):
            if not isinstance(actual, (list, tuple)) or not isinstance(reference, (list, tuple)) or len(actual) != len(reference):
                record["comparisons"] += 1
                record["failures"] += 1
                return
            for left, right in zip(actual, reference):
                self.compare(field, left, right, exact=exact)
            return
        record["comparisons"] += 1
        if isinstance(actual, bool) or isinstance(reference, bool) or actual is None or reference is None or isinstance(actual, str) or isinstance(reference, str):
            passed = type(actual) is type(reference) and actual == reference
        elif isinstance(actual, int) and isinstance(reference, int):
            passed = actual == reference
            delta = abs(actual - reference)
            record["max_absolute_difference"] = max(record["max_absolute_difference"], delta)
            if reference:
                record["max_relative_difference"] = max(record["max_relative_difference"], delta / abs(reference))
            elif delta:
                record["zero_reference_nonzero_differences"] = record.get("zero_reference_nonzero_differences", 0) + 1
        else:
            left, right = float(actual), float(reference)
            if not np.isfinite([left, right]).all():
                passed = False
                record["nonfinite_comparisons"] = record.get("nonfinite_comparisons", 0) + 1
            else:
                delta = abs(left - right)
                record["max_absolute_difference"] = max(record["max_absolute_difference"], delta)
                # Relative difference is undefined at reference zero; report it separately.
                if right != 0:
                    record["max_relative_difference"] = max(record["max_relative_difference"], delta / abs(right))
                elif delta:
                    record["zero_reference_nonzero_differences"] = record.get("zero_reference_nonzero_differences", 0) + 1
                passed = left == right if exact else delta <= ATOL + RTOL * abs(right)
        record["failures"] += int(not passed)

    def report(self):
        return {"passed": not any(row["failures"] for row in self.fields.values()),
                "rtol": RTOL, "atol": ATOL, "fields": self.fields,
                "relative_difference_at_zero": "undefined; count mismatches separately; absolute tolerance still applies"}


def median(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Cannot summarize empty or nonfinite metric")
    return float(np.median(values))


def correlation_summary(values):
    valid = [value for value in values if value is not None]
    return {"median": median(valid) if valid else None, "valid_tasks": len(valid),
            "null_tasks": len(values) - len(valid)}


def selector(metric, distances, horizon):
    physical_key = "physical_to_five_block_goal" if horizon == 5 else "physical_to_horizon_goal"
    candidates = metric["candidates"]
    if len(candidates) != 68:
        raise ValueError("Selector requires the frozen 68-candidate population")
    physical = [row[physical_key] for row in candidates]
    result = score_distractor_selection(
        candidates, np.asarray(distances),
        np.asarray([row["native_position_distance"] for row in physical]),
    )
    result["physical"] = physical[result["selected_candidate_index"]]
    return result


def selector_summary(selected):
    return {
        "tasks": len(selected),
        "success_count": sum(row["physical"]["native_success"] for row in selected),
        "success_rate": sum(row["physical"]["native_success"] for row in selected) / len(selected),
        "median_physical_rank_among_63": median([row["selected_physical_rank_among_63"] for row in selected]),
        "physical_medians": {key: median([row["physical"][key] for row in selected]) for key in PHYSICAL_KEYS},
        "feature_physical_spearman": correlation_summary([
            row["spearman_true_feature_vs_physical_distance_among_63"] for row in selected
        ]),
    }


def read_tasks(reader, spec, report, run_id, hash_key):
    hashes = report.get(hash_key, {})
    if set(hashes) != {f"matched-{index:03d}" for index in range(54)}:
        raise ValueError("Report must bind all 54 matched task files")
    rows = []
    for index in range(54):
        task_id = f"matched-{index:03d}"
        row = reader.sibling(spec, task_id + ".json", hashes[task_id])
        if row.get("task_id") != task_id or row.get("task_index") != index or row.get("run_id") != run_id or set(row.get("horizons", {})) != {"1", "2", "5"}:
            raise ValueError("Task identity/order/horizon coverage changed")
        rows.append(row)
    if len({row["family_id"] for row in rows}) != 9:
        raise ValueError("Matched task population must contain nine families")
    return rows


def check_encoder(actual, reference):
    for key in ("run_id", "arm", "encoder_seed", "encoder_run_id", "encoder_checkpoint_sha256", "encoder_config_hash", "encoder_code_revision", "transform_sha256"):
        if key not in actual or key not in reference or actual[key] != reference[key]:
            raise ValueError("DF/LEWM encoder identity mismatch: " + key)
    if actual["probe"]["manifest_sha256"] != reference["probe"]["manifest_sha256"] or actual["probe"]["identity"] != reference["probe"]["identity"]:
        raise ValueError("DF/LEWM saved probe identity mismatch")


def summarize_horizon(rows, horizon, moved):
    metrics = [row["horizons"][str(horizon)] for row in rows]
    predicted = [selector(metric, metric["predicted_feature_distances"], horizon) for metric in metrics]
    true = [selector(metric, metric["true_feature_distances"], horizon) for metric in metrics]
    ranks = [metric["expert_rank_predicted_recorded64"] for metric in metrics]
    true_ranks = [metric["expert_rank_true_feature_recorded64"] for metric in metrics]
    moved_ranks = [ranks[i] for i in moved.get(str(horizon), [])]
    correlation_names = metrics[0]["correlations"]
    return {
        "tasks": 54, "families": 9,
        "predicted_expert_rank_median": median(ranks),
        "true_feature_expert_rank_median": median(true_ranks),
        "expert_rank_q25": float(np.quantile(ranks, .25)),
        "expert_rank_q75": float(np.quantile(ranks, .75)),
        "rank1_count": sum(rank == 1 for rank in ranks),
        "rank_le_6_4_count": sum(rank <= 6.4 for rank in ranks),
        "true_feature_rank1_count": sum(rank == 1 for rank in true_ranks),
        "expert_all68_medians": {key: median([m[key] for m in metrics]) for key in (
            "expert_rank_predicted_all68", "expert_rank_true_feature_all68")},
        "t_moved_tasks": len(moved_ranks),
        "t_moved_predicted_expert_rank_median": median(moved_ranks) if moved_ranks else None,
        "t_moved_true_expert_rank_median": median([true_ranks[i] for i in moved.get(str(horizon), [])]) if moved_ranks else None,
        "predicted_selection_among_63": selector_summary(predicted),
        "true_feature_selection_among_63": selector_summary(true),
        "question_B_among_64": {key: median([m[key] for m in metrics]) for key in (
            "native_rank_predicted_best_to_five_goal_recorded64",
            "native_rank_true_feature_best_to_five_goal_recorded64")},
        "correlations": {population: {name: correlation_summary([m["correlations"][population][name] for m in metrics])
            for name in metrics[0]["correlations"][population]} for population in correlation_names},
        "hold_noise_farther_than_expert": {label: {"count": sum(m["hold_and_noise"][label]["farther_than_expert"] for m in metrics), "tasks": 54}
            for label in ("H", "N-0.1", "N-0.3", "N-1.0")},
        "rule_A_diagnostic": bool(median(ranks) <= 6.4 and median(moved_ranks) <= 6.4) if moved_ranks else None,
        "rule_B_diagnostic": bool(median(ranks) <= 6.4 and median(moved_ranks) <= 6.4
            and median([m["native_rank_predicted_best_to_five_goal_recorded64"] for m in metrics]) <= 6.4) if moved_ranks else None,
        "diagnostic_only_no_release_gate": True,
    }


def check_task_parity(audit, rows, reference_rows):
    actual_successes = {h: 0 for h in HORIZONS}
    expected_successes = {h: 0 for h in HORIZONS}
    for row, reference in zip(rows, reference_rows):
        for key in IDENTITY_KEYS:
            if row[key] != reference[key]:
                raise ValueError("DF task identity mismatch: " + key)
        for horizon in HORIZONS:
            actual = row["horizons"][str(horizon)]
            expected = reference["horizons"][str(horizon)]
            prefix = f"ranking.h{horizon}"
            audit.compare(prefix + ".true_distances", actual["true_feature_distances"], expected["true_feature_distances"])
            for a, b in zip(actual["candidates"], expected["physical_candidates"]):
                for key in ("candidate_index", "label", "physical_to_horizon_goal", "physical_to_five_block_goal"):
                    audit.compare(prefix + "." + key, a[key], b[key], exact=True)
            actual_rank = actual["expert_rank_true_feature_recorded64"]
            audit.compare(prefix + ".true_expert_rank64", actual_rank, _rank(np.asarray(expected["true_feature_distances"][:64]), 0), exact=True)
            audit.compare(prefix + ".true_expert_rank68", actual["expert_rank_true_feature_all68"], _rank(np.asarray(expected["true_feature_distances"]), 0), exact=True)
            actual_pick = selector(actual, actual["true_feature_distances"], horizon)
            expected_metric = {"candidates": expected["physical_candidates"]}
            expected_pick = selector(expected_metric, expected["true_feature_distances"], horizon)
            for key in ("selected_candidate_index", "selected_candidate_label"):
                audit.compare(prefix + ".true_pick." + key, actual_pick[key], expected_pick[key], exact=True)
            audit.compare(prefix + ".true_pick.native_success", actual_pick["physical"]["native_success"], expected_pick["physical"]["native_success"], exact=True)
            actual_successes[horizon] += int(actual_pick["physical"]["native_success"])
            expected_successes[horizon] += int(expected_pick["physical"]["native_success"])
    for horizon in HORIZONS:
        audit.compare(f"ranking.h{horizon}.true_pick.success_count", actual_successes[horizon], expected_successes[horizon], exact=True)


def normalize_prediction(report):
    return report.get("prediction", report)


def df_ranking_summary(rows, horizon, moved):
    metrics = [row["horizons"][str(horizon)] for row in rows]
    scores = [np.asarray(m["averaged_distances"]["8"]["mean_distance"], dtype=np.float64) for m in metrics]
    true = [np.asarray(m["true_feature_distances"], dtype=np.float64) for m in metrics]
    ranks = [_rank(value[:64], 0) for value in scores]
    predicted_picks = [selector({"candidates": m["physical_candidates"]}, value, horizon)
                       for m, value in zip(metrics, scores)]
    true_picks = [selector({"candidates": m["physical_candidates"]}, value, horizon)
                 for m, value in zip(metrics, true)]
    return {
        "tasks": 54, "distance_definition": "mean of 8 squared distances",
        "expert_rank_median_mean_distance8": median(ranks),
        "expert_rank_median_draw0": median([_rank(np.asarray(m["single_draw_distances"])[0, :64], 0) for m in metrics]),
        "rank_le_6_4_count": sum(value <= 6.4 for value in ranks),
        "t_moved_tasks": len(moved.get(str(horizon), [])),
        "t_moved_expert_rank_median": median([ranks[i] for i in moved[str(horizon)]]) if str(horizon) in moved else None,
        "predicted_selection_among_63": selector_summary(predicted_picks),
        "true_feature_selection_among_63": selector_summary(true_picks),
        "true_feature_expert_rank_median": median([_rank(value[:64], 0) for value in true]),
        "predicted_true_spearman_recorded64": correlation_summary([_spearman(a[:64], b[:64]) for a, b in zip(scores, true)]),
    }


def check_prediction_parity(audit, current, prediction, baseline):
    expected = normalize_prediction(prediction)
    if current["windows"] != 13_534 or expected["windows"] != 13_534 or baseline["windows"] != 13_534:
        raise ValueError("Prediction/baseline window coverage differs")
    if any(set(record["horizons"]) != {"1", "2", "4", "8"} for record in (current, expected, baseline)):
        raise ValueError("Known-action reference horizon coverage changed")
    for horizon in POSE_HORIZONS:
        a = current["horizons"][str(horizon)]
        b = expected["horizons"][str(horizon)]
        c = baseline["horizons"][str(horizon)]
        audit.compare(f"prediction.h{horizon}.true_feature_probe_baseline", a["true_feature_probe_baseline"], b["true_feature_probe_baseline"])
        audit.compare(f"prediction.h{horizon}.baseline_true_probe", a["true_feature_probe_baseline"], c["true_feature_probe_baseline"])
        audit.compare(f"prediction.h{horizon}.copy_last_pose", a["copy_last_pose"], c["copy_last_pose"])
        audit.compare(f"prediction.h{horizon}.copy_last_feature_mse", a["copy_last_feature_mse"], c["feature_mse_within_arm_diagnostic"])


def read_run(reader, entry, run_id, moved):
    report = reader.read(entry["evaluation_report"])
    exit_record = reader.read(entry["exit_receipt"])
    if exit_record.get("run_id") != run_id or type(exit_record.get("exit_code")) is not int or exit_record["exit_code"] != 0 or exit_record.get("report_sha256") != entry["evaluation_report"]["sha256"]:
        raise ValueError("A matching successful evaluation worker exit is required")
    identity = report.get("training_identity", {})
    if (report.get("status") != "completed" or report.get("run_id") != run_id
        or report.get("evaluation_code_revision") != EVALUATION_REVISION
        or report.get("training_revision") != TRAINING_REVISION
        or identity.get("run_id") != run_id or identity.get("code_revision") != TRAINING_REVISION
        or report.get("recipe_digest") != recipe_digest() or report.get("optimizer_updates") != 0
        or report.get("known_action_windows") != 13_534):
        raise ValueError("LEWM final evaluation identity/completion mismatch")
    for key, reference_key in (("tasks_sha256", "tasks"), ("candidate_index_sha256", "candidate_index"),
        ("candidate_sha256", "candidates"), ("outcomes_sha256", "outcomes"),
        ("df001_assets_sha256", "df001_assets"), ("prepared_index_sha256", "prepared_index"),
        ("prepared_frames_sha256", "prepared_frames")):
        if report.get(key) != RANKING_INPUT_HASHES[reference_key]:
            raise ValueError("LEWM frozen input identity mismatch: " + key)
    rows = read_tasks(reader, entry["evaluation_report"], report, run_id, "ranking_task_report_sha256")
    known = reader.sibling(entry["evaluation_report"], "known-action-report.json", report["known_action_report_sha256"])
    ranking = reader.read(entry["df_ranking"])
    prediction = reader.read(entry["df_prediction"])
    if (ranking.get("status") != "completed" or ranking.get("run_id") != run_id
        or ranking.get("draws_per_task") != 8 or ranking.get("tasks") != 54
        or ranking.get("optimizer_updates") != 0
        or prediction.get("status") != "fixed-known-action-validation-200k"
        or prediction.get("run_id") != run_id or prediction.get("checkpoint_update") != 200_000
        or prediction.get("checkpoint_sha256") != ranking.get("checkpoint_sha256")):
        raise ValueError("DF reference must be the same run's completed 200k prediction/K8 ranking")
    check_encoder(report["encoder_identity"], ranking["encoder_identity"])
    for key in ("tasks_sha256", "candidate_index_sha256", "candidate_sha256"):
        if ranking.get(key) != report[key]:
            raise ValueError("DF ranking frozen population differs")
    df_rows = read_tasks(reader, entry["df_ranking"], ranking, run_id, "task_report_sha256")
    if "copy_last_baseline" in prediction:
        baseline = prediction["copy_last_baseline"]
        check_encoder(report["encoder_identity"], prediction["encoder_identity"])
    else:
        baseline = reader.read(entry["df_copy_last"])
        if baseline.get("run_id") != run_id:
            raise ValueError("ABC copy-last reference run mismatch")
        check_encoder(report["encoder_identity"], baseline["encoder"])
    audit = ParityAudit()
    check_prediction_parity(audit, known, prediction, baseline)
    check_task_parity(audit, rows, df_rows)
    context_counts = dict(Counter(str(row["context_features"]) for row in rows))
    if context_counts != {"1": 3, "2": 6, "3": 45}:
        raise ValueError("LEWM context coverage changed")
    if run_id == "D-seed0" and (report["encoder_identity"].get("encoder_eligible") is not False or not report["encoder_identity"].get("eligibility_exception")):
        raise ValueError("D raw failed-gate exception must remain explicit")
    summary = {
        "run_id": run_id, "encoder_identity": report["encoder_identity"],
        "evaluation_checkpoint_sha256": report["training_checkpoint_sha256"],
        "context_frame_counts": context_counts, "ranking": {},
        "known_action": known["horizons"],
        "DF_known_action_reference": normalize_prediction(prediction)["horizons"],
        "parity_audit": audit.report(),
    }
    for horizon in HORIZONS:
        summary["ranking"][str(horizon)] = summarize_horizon(rows, horizon, moved)
        summary["ranking"][str(horizon)]["DF_200k_reference"] = df_ranking_summary(df_rows, horizon, moved)
    return summary, tuple(tuple(row[key] for key in IDENTITY_KEYS if key != "run_id") for row in rows)


def markdown(summary):
    lines = ["# LEWM final deterministic benchmark summary", "", summary["limitations"], "",
             "Parity audit: " + ("PASS" if summary["parity_passed"] else "FAIL — comparison must not be treated as matched until resolved"), "",
             "| Arm | Blocks | Predicted success / tasks | True-feature success / tasks | Predicted expert median /64 | True expert median /64 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for run_id, record in summary["runs"].items():
        for h, metric in record["ranking"].items():
            lines.append(f"| {run_id} | {h} | {metric['predicted_selection_among_63']['success_count']}/54 | {metric['true_feature_selection_among_63']['success_count']}/54 | {metric['predicted_expert_rank_median']:.3g} | {metric['true_feature_expert_rank_median']:.3g} |")
    lines += ["", "Pose scores below are dimensionless train-variance-normalized errors; pusher uses visible rows only.", "",
              "| Arm | Horizon | T position | T angle | Pusher | Copy-last T position | True-feature T position | Rows / visible |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for run_id, record in summary["runs"].items():
        for h, metric in record["known_action"].items():
            pose = metric["pose_probe"]
            lines.append(f"| {run_id} | {h} | {pose['T_position']:.6g} | {pose['T_angle']:.6g} | {pose['pusher_position']} | {metric['copy_last_pose']['T_position']:.6g} | {metric['true_feature_probe_baseline']['T_position']:.6g} | {pose['rows']} / {pose['visible_rows']} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "prepared", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    verify_source(args.code_revision)
    if args.output.exists():
        raise FileExistsError("Summary output must be fresh")
    checkout = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip()).resolve()
    if checkout == args.output.resolve() or checkout in args.output.resolve().parents:
        raise ValueError("Summary output must be outside the source checkout")
    reader = JsonInputs()
    try:
        input_map = json.loads(args.inputs.read_text())
        if set(input_map["runs"]) != set(RUN_IDS):
            raise ValueError("Exactly six seed0 LEWM runs are required")
        index_path = args.prepared / "index.json"
        if sha256_file(index_path) != RANKING_INPUT_HASHES["prepared_index"]:
            raise ValueError("Prepared index differs from frozen benchmark")
        moved = json.loads(index_path.read_text())["t_moved_task_indices"]
        if {key: len(moved[key]) for key in ("1", "2")} != {"1": 22, "2": 29}:
            raise ValueError("T-moved subset coverage changed")
        runs, populations = {}, []
        for run_id in RUN_IDS:
            runs[run_id], population = read_run(reader, input_map["runs"][run_id], run_id, moved)
            populations.append(population)
        if len(set(populations)) != 1:
            raise ValueError("Six runs must use identical matched tasks")
        summary = {
            "status": "completed", "summary_code_revision": args.code_revision,
            "evaluation_code_revision": EVALUATION_REVISION, "training_revision": TRAINING_REVISION,
            "inputs_sha256": sha256_file(args.inputs), "prepared_index_sha256": sha256_file(index_path),
            "input_evidence_sha256": reader.evidence,
            "parity_passed": all(record["parity_audit"]["passed"] for record in runs.values()),
            "runs": runs, "optimizer_updates": 0,
            "limitations": "One encoder/predictor seed per arm; 54 paired validation tasks in nine families, not independent training replicates. No winner claim. Native128 LEWM, final epoch100/299400 updates. Ranking context <=3 versus DF<=5 (12 tasks same,42 shorter); rollout history last3 versus DF full generated history. Deterministic single pass versus sampled DF prediction and K8 mean-distance ranking headline. No K8/noise variance or checkpoint-selection experiment. D raw despite failed encoder moment gate; exception retained. Pose scores dimensionless, physical selection errors pixels/radians. Test closed; no planning.",
        }
        if not summary["parity_passed"]:
            summary["status"] = "parity-failed"
        args.output.mkdir(parents=True, exist_ok=False)
        write_json_new(args.output / "summary.json", summary)
        (args.output / "summary.md").write_text(markdown(summary))
        print("LEWM_SUMMARY", summary["status"], args.output, flush=True)
        if not summary["parity_passed"]:
            raise SystemExit(2)
    finally:
        reader.close()


if __name__ == "__main__":
    main()
