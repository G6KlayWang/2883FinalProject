import unittest
import hashlib
import json

import numpy as np
import torch

from scripts.lewm.evaluate import (
    _load_final_predictor,
    distractor_pick,
    known_action_inputs,
)
from scripts.lewm.config import RECIPE, recipe_digest, update_budget
from scripts.lewm.evaluation_provenance import (
    validate_final_training_artifacts,
    validate_validation_dataset_identity,
)
from scripts.lewm.model import Predictor


class EvaluationAdapterTests(unittest.TestCase):
    def test_validation_identity_allows_only_fixed_horizon_change(self):
        stored = {
            "feature_manifest_sha256": "features",
            "normalizer_digest": "normalizer",
            "transform_sha256": None,
            "stride": 1,
            "split": "validation",
            "sampling": "uniform-windows-drop-last",
            "horizon": 3,
            "windows": 18_988,
        }
        current = {**stored, "horizon": 9, "windows": 13_534}
        validate_validation_dataset_identity(stored, current)
        for key in stored:
            with self.subTest(changed_field=key):
                changed = {**current, key: "changed"}
                with self.assertRaises(ValueError):
                    validate_validation_dataset_identity(stored, changed)
        for key in ("horizon", "windows"):
            with self.subTest(changed_stored_field=key):
                with self.assertRaises(ValueError):
                    validate_validation_dataset_identity({**stored, key: -1}, current)
        for side in ("stored", "current"):
            with self.subTest(missing_identity_field=side):
                changed = dict(stored if side == "stored" else current)
                del changed["transform_sha256"]
                with self.assertRaises(ValueError):
                    validate_validation_dataset_identity(
                        changed if side == "stored" else stored,
                        changed if side == "current" else current,
                    )

    def test_known_action_inputs_use_only_two_real_context_frames(self):
        e0 = torch.full((2, 128), -1.0)
        tokens = torch.zeros((2, 9, 138))
        for step in range(9):
            tokens[:, step, :10] = float(step + 10)
            tokens[:, step, 10:] = float(step + 20)

        initial, observed, future, truth = known_action_inputs(e0, tokens)

        self.assertEqual(tuple(initial.shape), (2, 2, 128))
        self.assertTrue(torch.equal(initial[:, 0], e0))
        self.assertTrue(torch.equal(initial[:, 1], tokens[:, 0, 10:]))
        self.assertEqual(tuple(observed.shape), (2, 1, 10))
        self.assertTrue(torch.equal(observed[:, 0], tokens[:, 0, :10]))
        self.assertEqual(tuple(future.shape), (2, 8, 10))
        self.assertTrue(torch.equal(future, tokens[:, 1:, :10]))
        self.assertEqual(tuple(truth.shape), (2, 4, 128))
        self.assertTrue(torch.equal(truth, tokens[:, [1, 2, 4, 8], 10:]))

    def test_distractor_pick_excludes_expert_and_reports_expert_rank64(self):
        distances = np.asarray([0.0] + list(range(1, 64)) + [100, 101, 102, 103.0])
        picked, expert_rank = distractor_pick(distances)
        self.assertEqual(picked, 1)
        self.assertEqual(expert_rank, 1.0)
        distances[12] = -1.0
        picked, _ = distractor_pick(distances)
        self.assertEqual(picked, 12)

    def test_final_checkpoint_loader_returns_fp32_eval_model(self):
        source = Predictor()
        state = {"model": source.state_dict()}
        loaded = _load_final_predictor(state, device="cpu")
        self.assertIsInstance(loaded, Predictor)
        self.assertFalse(loaded.training)
        self.assertTrue(all(parameter.dtype == torch.float32 for parameter in loaded.parameters()))

    def test_final_artifact_identity_requires_training_revision_and_full_budget(self):
        identity = {
            "run_id": "A-seed0",
            "code_revision": "e327541783863f3d0d5c8056adba4278a76d66a6",
            "recipe_digest": recipe_digest(),
            "assets_index_sha256": "assets",
            "encoder_assets": {"arm": "A"},
        }
        identity_sha256 = hashlib.sha256(
            json.dumps(identity, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        identity["run_identity_sha256"] = identity_sha256
        report = {
            "status": "completed",
            "run_id": "A-seed0",
            "code_revision": identity["code_revision"],
            "recipe_digest": recipe_digest(),
            "identity_sha256": identity_sha256,
            "assets_sha256": "assets",
            "encoder_assets": identity["encoder_assets"],
            "completed_updates": 299400,
            "checkpoint_role": "final",
            "checkpoint_sha256": "checkpoint",
            "update_budget": update_budget(RECIPE["data"]["train_windows_expected"]),
        }
        state = {
            "checkpoint_version": 1,
            "kind": "lewm-frozen-feature-predictor",
            "identity": identity,
            "recipe_digest": recipe_digest(),
            "recipe": RECIPE,
            "completed_updates": 299400,
            "epoch": 100,
            "batch_cursor": 0,
            "model": {},
        }
        ledger = {
            "identity": identity,
            "status": "completed",
            "completed_updates": 299400,
            "epoch": 100,
            "last_checkpoint_sha256": "checkpoint",
        }
        run_record = {"identity": identity, "recipe_digest": recipe_digest(), "recipe": RECIPE}
        validate_final_training_artifacts(
            run_id="A-seed0",
            code_revision=identity["code_revision"],
            assets_sha256="assets",
            checkpoint_sha256="checkpoint",
            state=state,
            report=report,
            ledger=ledger,
            run_record=run_record,
            identity_sha256=identity_sha256,
        )
        state["completed_updates"] = 50000
        with self.assertRaises(ValueError):
            validate_final_training_artifacts(
                run_id="A-seed0",
                code_revision=identity["code_revision"],
                assets_sha256="assets",
                checkpoint_sha256="checkpoint",
                state=state,
                report=report,
                ledger=ledger,
                run_record=run_record,
                identity_sha256=identity_sha256,
            )


if __name__ == "__main__":
    unittest.main()
