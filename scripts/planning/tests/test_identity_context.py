"""Minimal artifact refusal and real normalized-history assembly checks."""

from pathlib import Path
import copy
import importlib
import unittest
import numpy as np
import torch
from scripts.df.normalization import ActionNormalizer


class IdentityContextTests(unittest.TestCase):
    def test_final_identity_refuses_wrong_revision_hash_count_and_context_is_aligned(
        self,
    ):
        self.assertTrue(Path("scripts/planning/artifacts.py").exists())
        artifacts = importlib.import_module("scripts.planning.artifacts")
        planner = importlib.import_module("scripts.planning.planner")
        identity = {
            "recipe": "recipe",
            "run": {
                "code_revision": artifacts.TRAINING_REVISION,
                "run_id": "A-seed0",
                "assets_index_sha256": "assets",
            },
        }
        state = {
            "identity": identity,
            "kind": "diffusion-forcing",
            "checkpoint_role": "final",
            "attempted_updates": 50000,
            "completed_updates": 50000,
            "sampler_next_update": 50000,
            "scheduler_next_update": 50000,
        }
        ledger = {
            "identity": identity,
            "last_checkpoint_sha256": "hash",
            "attempted_updates": 50000,
            "completed_updates": 50000,
        }
        kwargs = dict(
            digest="hash",
            run_id="A-seed0",
            assets_sha256="assets",
            recipe_digest="recipe",
        )
        artifacts.validate_final_identity(state, ledger, **kwargs)
        for key, value in (
            ("checkpoint_role", "periodic"),
            ("completed_updates", 49999),
            ("scheduler_next_update", 49999),
        ):
            bad = copy.deepcopy(state)
            bad[key] = value
            with self.assertRaises(ValueError):
                artifacts.validate_final_identity(bad, ledger, **kwargs)
        with self.assertRaises(ValueError):
            artifacts.validate_final_identity(
                state, ledger, **dict(kwargs, digest="tampered")
            )
        bad = copy.deepcopy(state)
        bad["identity"]["run"]["code_revision"] = "new-evaluation-source"
        with self.assertRaises(ValueError):
            artifacts.validate_final_identity(bad, ledger, **kwargs)
        normalizer = ActionNormalizer(np.array([1.0, 2.0]), np.array([2.0, 4.0]), 1, {})
        values = torch.arange(7, dtype=torch.float32)[:, None].expand(7, 128)
        blocks = [np.full((5, 2), k, dtype=np.float32) for k in range(6)]
        context = planner.context_tokens(values, blocks, normalizer)
        self.assertEqual(tuple(context.shape), (5, 138))
        torch.testing.assert_close(context[0, :10], torch.zeros(10))
        torch.testing.assert_close(
            context[:, 10], torch.arange(2, 7, dtype=torch.float32)
        )
        expected = normalizer.apply(blocks[2]).reshape(10)
        np.testing.assert_array_equal(context[1, :10].numpy(), expected)
        initial = planner.context_tokens(values[:1], [], normalizer)
        self.assertEqual(tuple(initial.shape), (1, 138))
        torch.testing.assert_close(initial[0, :10], torch.zeros(10))

    def test_matched_gate_refuses_missing_or_failed_pilot_exit_receipt(self):
        import json
        import tempfile
        from scripts.planning.validation import pilot_summary
        from scripts.planning.config import PlanningConfig
        from scripts.df.runtime import RUN_IDS

        config = PlanningConfig()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "exits").mkdir()
            for run_id in RUN_IDS:
                (root / run_id).mkdir()
                report = dict(
                    status="completed",
                    scope="pilot",
                    tasks=9,
                    run_id=run_id,
                    tasks_sha256="tasks",
                    assets_index_sha256="assets",
                    code_revision="new",
                    planning_recipe_digest=config.digest(),
                    guidance_sanity=True,
                    clipped_components=0,
                    action_components=900,
                    matched_estimate_seconds=60,
                    evaluation_gpu_uuid="GPU-example",
                )
                (root / run_id / "report.json").write_text(json.dumps(report))
            kwargs = dict(
                task_sha256="tasks",
                assets_sha256="assets",
                revision="new",
                config=config,
            )
            with self.assertRaisesRegex(ValueError, "exit"):
                pilot_summary(root, **kwargs)
            for run_id in RUN_IDS:
                (root / "exits" / (run_id + ".json")).write_text(
                    json.dumps(dict(run_id=run_id, exit_code=0, gpu_uuid="GPU-example"))
                )
            self.assertEqual(pilot_summary(root, **kwargs)["pooled_clip_fraction"], 0)
            path = root / "exits" / (RUN_IDS[0] + ".json")
            path.write_text(
                json.dumps(dict(run_id=RUN_IDS[0], exit_code=1, gpu_uuid="GPU-example"))
            )
            with self.assertRaisesRegex(ValueError, "exit"):
                pilot_summary(root, **kwargs)
