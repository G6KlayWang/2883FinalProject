"""One metadata/scoring fixture for the read-only LEWM report adapter."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.lewm.summarize import (
    ATOL, RTOL, JsonInputs, ParityAudit, check_task_parity,
    read_tasks, selector, selector_summary,
    read_run,
)


class SummaryFixtureTest(unittest.TestCase):
    def test_saved_scoring_and_exact_vs_float_parity(self):
        physical = [{
            "native_position_distance": float(i), "T_position_px": float(i),
            "T_angle_rad": 0.0, "pusher_position_px": 0.0,
            "native_success": i < 20, "native_state_distance": float(i),
        } for i in range(68)]
        candidates = [{
            "candidate_index": i,
            "label": "E" if i == 0 else "D" if i < 64 else ["N-0.1", "N-0.3", "N-1.0", "H"][i - 64],
            "physical_to_horizon_goal": physical[i],
            "physical_to_five_block_goal": physical[i],
        } for i in range(68)]
        # Expert has the smallest value; two distractors tie. The first distractor wins.
        distances = [0.0] + [1.0, 1.0] + list(np.arange(3, 68, dtype=float))
        metric = {"candidates": candidates, "true_feature_distances": distances,
                  "expert_rank_true_feature_recorded64": 1.0,
                  "expert_rank_true_feature_all68": 1.0}
        selected = selector(metric, distances, 1)
        self.assertEqual(selected["selected_candidate_index"], 1)
        self.assertEqual(selected["selected_physical_rank_among_63"], 1.0)
        self.assertEqual(selector_summary([selected])["success_count"], 1)
        rows, references = [], []
        for index in range(54):
            identity = {"task_id": f"matched-{index:03d}", "task_index": index,
                        "episode_id": index + 10, "family_id": index // 6,
                        "offset": 0, "run_id": "A-seed0"}
            rows.append({**identity, "horizons": {str(h): metric for h in (1, 2, 5)}})
            references.append({**identity, "horizons": {str(h): {
                "true_feature_distances": distances,
                "physical_candidates": candidates,
            } for h in (1, 2, 5)}})
        audit = ParityAudit()
        check_task_parity(audit, rows, references)
        self.assertTrue(audit.report()["passed"])
        audit.compare("float_allowed", 1.0 + RTOL / 2, 1.0)
        audit.compare("zero_allowed", ATOL / 2, 0.0)
        audit.compare("float_refused", 1.0 + 2 * RTOL, 1.0)
        audit.compare("exact_physics", 1.0 + 1e-8, 1.0, exact=True)
        audit.compare("exact_rank", 1.5, 1.0, exact=True)
        self.assertFalse(audit.report()["passed"])
        self.assertEqual(audit.fields["float_allowed"]["failures"], 0)
        self.assertEqual(audit.fields["zero_allowed"]["failures"], 0)
        for field in ("float_refused", "exact_physics", "exact_rank"):
            self.assertEqual(audit.fields[field]["failures"], 1)
        self.assertGreater(audit.fields["float_refused"]["max_absolute_difference"], RTOL)
        # Bind actual metadata byte hashes and refuse incomplete coverage.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            hashes = {}
            for row in rows:
                content = json.dumps(row).encode()
                (root / (row["task_id"] + ".json")).write_bytes(content)
                hashes[row["task_id"]] = hashlib.sha256(content).hexdigest()
            reader = JsonInputs()
            report_spec = {"path": str(root / "report.json")}
            self.assertEqual(len(read_tasks(reader, report_spec,
                {"hashes": hashes}, "A-seed0", "hashes")), 54)
            del hashes["matched-053"]
            with self.assertRaises(ValueError):
                read_tasks(reader, report_spec, {"hashes": hashes}, "A-seed0", "hashes")
            reader.close()
        class ReceiptFixture:
            def __init__(self, receipt):
                self.receipt = receipt

            def read(self, spec):
                return self.receipt if spec == "exit" else {}

        for bad_exit in ({}, {"run_id": "A-seed0", "exit_code": 1, "report_sha256": "hash"}):
            with self.assertRaises(ValueError):
                read_run(ReceiptFixture(bad_exit), {
                    "evaluation_report": {"sha256": "hash"}, "exit_receipt": "exit"
                }, "A-seed0", {})


if __name__ == "__main__":
    unittest.main()
