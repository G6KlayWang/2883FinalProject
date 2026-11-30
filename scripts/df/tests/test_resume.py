"""Essential check5: exact resume, explicit crash-tail archive and isolated RNGs."""

from pathlib import Path
import json
import tempfile
import shutil
import io
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from scripts.data.file_io import sha256_file
from scripts.df.tests.helpers import implementation
from scripts.df.tests.test_training import config, SyntheticSequences


class ResumeTests(unittest.TestCase):
    def test_exact_resume_archives_crash_tail_keeps_time_and_refuses_identity_change(
        self,
    ):
        training = implementation("training")
        validation = implementation("validate")
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            identity = {"source_revision": "fixture", "assets": "same"}
            direct = training.DFTrainer(
                config(), SyntheticSequences(), root / "direct", identity, device="cpu"
            )
            direct.run(stop_at=4)
            # Final checkpoint exists, but the process died before its final report.
            launch = implementation("launch")
            train_cli = implementation("train")
            from scripts.encoders.queue_state import QueueStore

            queue_root = root / "queue"
            spec = {
                "run_id": "A-seed0",
                "config_hash": config().digest(),
                "code_revision": "fixture",
                "max_updates": 4,
            }
            store = QueueStore(queue_root, {}, [spec], resume=False)
            store.state["phase"] = "S3"
            run = store.run("A-seed0")
            run.update(
                state="running",
                completed_updates=2,
                gpu_uuid="GPU-fixture",
                attempts=[
                    {"exit_code": -9, "reason": "hard stop after final checkpoint"}
                ],
            )
            directory = queue_root / "runs/A-seed0"
            shutil.copytree(root / "direct", directory)
            args = SimpleNamespace(
                code_revision="fixture",
                assets=root / "assets.json",
                smoke=False,
                authorization=root / "authorization.json",
            )
            self.assertFalse(launch.valid_final_report(directory, run))
            stale = b'{"status":"completed","completed_updates":2}\n'
            (directory / "training_report.json").write_bytes(stale)
            with patch("scripts.df.launch.run_identity", return_value=identity):
                launch.reconcile(store, args, config())
            self.assertEqual(run["completed_updates"], 4)
            self.assertNotEqual(run["state"], "completed")
            self.assertTrue(run["needs_finalization"])
            before_finalization = {
                name: (directory / name).read_bytes()
                for name in (
                    "run_state.json",
                    "run_record.json",
                    "metrics.jsonl",
                    "step-000004.pt",
                )
            }
            dispatched = []

            def launch_finalization(row, gpu, target, gate):
                dispatched.append((row["run_id"], target))
                store.start(
                    row["run_id"], gpu, target, {"purpose": "zero-update-finalization"}
                )
                final_args = SimpleNamespace(
                    output=directory,
                    resume=directory / "step-000004.pt",
                    code_revision="fixture",
                    run_id="A-seed0",
                    ready_file=None,
                )
                with patch.object(
                    training.DFTrainer,
                    "run",
                    side_effect=AssertionError("No updates during finalization"),
                ):
                    train_cli.finalize_training_report(
                        final_args, config(), direct.dataset, identity, gpu
                    )
                runner.active[row["run_id"]] = {
                    "child": SimpleNamespace(poll=lambda: 0),
                    "log": io.StringIO(),
                    "ready": root / "unused-ready",
                    "ready_at": None,
                    "gpu": gpu,
                }

            runner = launch.DFQueueRunner(
                store,
                SimpleNamespace(uuids=["GPU-fixture"]),
                lambda *unused: [],
                stream=io.StringIO(),
                poll_seconds=0,
            )
            with patch.object(runner, "_launch", side_effect=launch_finalization):
                self.assertEqual(runner.run(), 0)
            self.assertEqual(dispatched, [("A-seed0", 4)])
            self.assertEqual(run["state"], "completed")
            self.assertTrue(launch.valid_final_report(directory, run))
            self.assertEqual(run["attempts"][0]["exit_code"], -9)
            for name, payload in before_finalization.items():
                self.assertEqual((directory / name).read_bytes(), payload)
            final_report = json.loads((directory / "training_report.json").read_text())
            self.assertEqual(final_report["completed_updates_this_attempt"], 0)
            self.assertIsNone(final_report["peak_gpu_memory_bytes_this_attempt"])
            archived = list(
                directory.glob("finalization-*-previous-training_report.json")
            )
            self.assertEqual(len(archived), 1)
            self.assertEqual(archived[0].read_bytes(), stale)
            reference_global_rng = torch.get_rng_state().clone()
            interrupted = training.DFTrainer(
                config(),
                SyntheticSequences(),
                root / "interrupted",
                identity,
                device="cpu",
            )

            def crash(row):
                if row["update"] == 1:
                    validation.latent_prediction(
                        interrupted.model,
                        interrupted.schedule,
                        interrupted.dataset,
                        indices=[0],
                        device="cpu",
                        seed=77,
                        stabilization_level=2,
                    )
                if row["update"] == 3:
                    raise RuntimeError("external interruption fixture")

            with self.assertRaisesRegex(RuntimeError, "external interruption"):
                interrupted.run(stop_at=4, observer=crash)
            checkpoint = root / "interrupted/step-000002.pt"
            resume_hash = sha256_file(checkpoint)
            prior = json.loads((root / "interrupted/run_state.json").read_text())
            with self.assertRaisesRegex(ValueError, "identity"):
                training.DFTrainer(
                    config(),
                    SyntheticSequences(),
                    root / "interrupted",
                    {**identity, "assets": "changed"},
                    device="cpu",
                    resume=checkpoint,
                )
            # Interrupt rollback after atomic history replacement, before ledger write.
            with patch(
                "scripts.df.recovery.replace_json",
                side_effect=RuntimeError("recovery interruption"),
            ):
                with self.assertRaisesRegex(RuntimeError, "recovery interruption"):
                    training.DFTrainer(
                        config(),
                        SyntheticSequences(),
                        root / "interrupted",
                        identity,
                        device="cpu",
                        resume=checkpoint,
                    )
            self.assertTrue((root / "interrupted/recovery-pending.json").exists())
            restored = training.DFTrainer(
                config(),
                SyntheticSequences(),
                root / "interrupted",
                identity,
                device="cpu",
                resume=checkpoint,
            )
            self.assertGreaterEqual(restored.model_seconds, prior["model_seconds"])
            restored.run(stop_at=4)
            torch.testing.assert_close(
                reference_global_rng, torch.get_rng_state(), rtol=0, atol=0
            )
            self.assertEqual(restored.resume_sha256, resume_hash)
            self.assertFalse(checkpoint.exists())
            for key, value in direct.model.state_dict().items():
                torch.testing.assert_close(
                    value, restored.model.state_dict()[key], rtol=0, atol=0
                )
            for key, generator in direct.generators.items():
                torch.testing.assert_close(
                    generator.get_state(),
                    restored.generators[key].get_state(),
                    rtol=0,
                    atol=0,
                )
            self.assertEqual(
                direct.optimizer.state_dict()["param_groups"],
                restored.optimizer.state_dict()["param_groups"],
            )
            for key, state in direct.optimizer.state_dict()["state"].items():
                for name, value in state.items():
                    torch.testing.assert_close(
                        value,
                        restored.optimizer.state_dict()["state"][key][name],
                        rtol=0,
                        atol=0,
                    )
            records = list((root / "interrupted").glob("recovery-*/receipt.json"))
            self.assertEqual(len(records), 1)
            receipt = json.loads(records[0].read_text())
            self.assertEqual(receipt["discarded_completed_updates"], 1)
            rows = [
                json.loads(row)
                for row in (root / "interrupted/metrics.jsonl").read_text().splitlines()
            ]
            reference = [
                json.loads(row)
                for row in (root / "direct/metrics.jsonl").read_text().splitlines()
            ]
            self.assertEqual([r["update"] for r in rows], [1, 2, 3, 4])
            for actual, expected in zip(rows, reference):
                for key in ("action", "feature", "total", "lr"):
                    self.assertEqual(actual[key], expected[key])
