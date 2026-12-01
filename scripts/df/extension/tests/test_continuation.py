"""Two required DF-EXT-001 continuation safeguards on synthetic CPU data."""

from pathlib import Path
import pickle
import random
import tempfile
import unittest

import numpy as np
import torch

from scripts.df.tests.test_training import SyntheticSequences, config as small_config
from scripts.df.training import DFTrainer
from scripts.df.extension.continuation import ExtensionConfig, ContinuationTrainer


def make_parent(folder: Path, max_updates: int = 4):
    parent_config = small_config()
    parent_config = type(parent_config)(
        **{
            **parent_config.to_dict(),
            "max_updates": max_updates,
        }
    )
    dataset = SyntheticSequences()
    identity = {"source_revision": "parent-fixture", "assets": "fixture"}
    trainer = DFTrainer(
        parent_config, dataset, folder / "parent", identity, device="cpu"
    )
    trainer.run(stop_at=2)
    return parent_config, dataset, identity, folder / "parent/step-000002.pt"


def extension_run(parent_config, dataset, parent_identity, checkpoint, output, target):
    extension_config = ExtensionConfig(parent_config, max_updates=target)
    identity = {"source_revision": "extension-fixture", "assets": "fixture"}
    trainer = ContinuationTrainer(
        extension_config,
        dataset,
        output,
        identity,
        device="cpu",
        parent_checkpoint=checkpoint,
        parent_identity=parent_identity,
        expected_parent_updates=2,
    )
    return trainer


class ContinuationTests(unittest.TestCase):
    def test_parent_checkpoint_continuation_matches_uninterrupted_training(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            parent_config, dataset, parent_identity, checkpoint = make_parent(root)
            target_config = small_config()
            target_config = type(target_config)(
                **{**target_config.to_dict(), "max_updates": 6}
            )
            reference = DFTrainer(
                target_config,
                dataset,
                root / "reference",
                {"source_revision": "extension-fixture", "assets": "fixture"},
                device="cpu",
            )
            reference.run(stop_at=6)
            expected_python_rng = pickle.dumps(random.getstate())
            expected_numpy_rng = pickle.dumps(np.random.get_state())
            expected_torch_rng = torch.get_rng_state().clone()

            continued = extension_run(
                parent_config,
                dataset,
                parent_identity,
                checkpoint,
                root / "continued",
                target=6,
            )
            continued.run(stop_at=6)

            for name, expected in reference.model.state_dict().items():
                torch.testing.assert_close(
                    continued.model.state_dict()[name], expected, rtol=0, atol=0
                )
            reference_optimizer = reference.optimizer.state_dict()
            continued_optimizer = continued.optimizer.state_dict()
            self.assertEqual(
                continued_optimizer["param_groups"],
                reference_optimizer["param_groups"],
            )
            self.assertEqual(
                continued_optimizer["state"].keys(),
                reference_optimizer["state"].keys(),
            )
            for parameter_id, expected_state in reference_optimizer["state"].items():
                for name, expected in expected_state.items():
                    actual = continued_optimizer["state"][parameter_id][name]
                    if isinstance(expected, torch.Tensor):
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    else:
                        self.assertEqual(actual, expected)
            for name, expected in reference.generators.items():
                torch.testing.assert_close(
                    continued.generators[name].get_state(),
                    expected.get_state(),
                    rtol=0,
                    atol=0,
                )
            self.assertEqual(pickle.dumps(random.getstate()), expected_python_rng)
            self.assertEqual(pickle.dumps(np.random.get_state()), expected_numpy_rng)
            self.assertTrue(torch.equal(torch.get_rng_state(), expected_torch_rng))
            self.assertEqual(continued.completed_updates, 6)
            self.assertEqual(continued.attempted_updates, 6)

    def test_continuation_leaves_parent_run_files_byte_identical(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            parent_config, dataset, parent_identity, checkpoint = make_parent(root)
            parent_dir = checkpoint.parent
            before = {
                path.relative_to(parent_dir): path.read_bytes()
                for path in parent_dir.rglob("*")
                if path.is_file()
            }

            trainer = extension_run(
                parent_config,
                dataset,
                parent_identity,
                checkpoint,
                root / "continued",
                target=6,
            )
            trainer.run(stop_at=6)

            after = {
                path.relative_to(parent_dir): path.read_bytes()
                for path in parent_dir.rglob("*")
                if path.is_file()
            }
            self.assertEqual(after, before)


if __name__ == "__main__":
    unittest.main()
