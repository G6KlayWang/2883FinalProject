"""Essential check4: finite actual cached update and isolated prediction diagnostics."""

from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from scripts.df.tests.helpers import implementation


class SyntheticSequences:
    def __init__(self):
        self.values = (
            np.random.default_rng(19).normal(size=(8, 10, 138)).astype(np.float32)
        )
        self.values[:, 0, :10] = 0
        self.identity = {"fixture": "cached-only-v1"}

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        return {
            "e0": self.values[index, 0, 10:],
            "tokens": self.values[index, 1:],
            "metadata": {
                "episode_id": index,
                "frame_indices": tuple(range(0, 50, 5)),
                "split": "train",
            },
        }


def config():
    return implementation("config").DFConfig(
        profile="synthetic",
        width=16,
        layers=1,
        heads=2,
        feedforward=32,
        batch_size=2,
        max_updates=4,
        warmup_updates=2,
        timesteps=8,
        sampling_steps=4,
        stabilization_level=2,
        checkpoint_every=2,
        keep_checkpoints=1,
        validation_every=0,
    )


class TrainingTests(unittest.TestCase):
    def test_cached_update_finite_prediction_does_not_change_training_state(self):
        training = implementation("training")
        validation = implementation("validate")
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as folder:
            trainer = training.DFTrainer(
                config(),
                SyntheticSequences(),
                Path(folder) / "run",
                {"source_revision": "fixture", "assets": "fixture"},
                device="cpu",
            )
            before = {k: v.clone() for k, v in trainer.model.state_dict().items()}
            checkpoint = trainer.run(stop_at=1)
            self.assertTrue(checkpoint.exists())
            self.assertEqual(trainer.completed_updates, 1)
            self.assertTrue(
                any(
                    not torch.equal(before[k], v)
                    for k, v in trainer.model.state_dict().items()
                )
            )
            self.assertTrue(
                all(torch.isfinite(p).all() for p in trainer.model.parameters())
            )
            streams = {k: g.get_state().clone() for k, g in trainer.generators.items()}
            global_state = torch.get_rng_state().clone()
            parameters = {k: v.clone() for k, v in trainer.model.state_dict().items()}
            report = validation.latent_prediction(
                trainer.model,
                trainer.schedule,
                trainer.dataset,
                indices=[0],
                device="cpu",
                seed=123,
                stabilization_level=2,
            )
            self.assertEqual(set(report["horizons"]), {"1", "2", "4", "8"})
            self.assertEqual(report["windows"], 1)
            for key, value in parameters.items():
                torch.testing.assert_close(
                    value, trainer.model.state_dict()[key], rtol=0, atol=0
                )
            for key, value in streams.items():
                torch.testing.assert_close(
                    value, trainer.generators[key].get_state(), rtol=0, atol=0
                )
            torch.testing.assert_close(
                global_state, torch.get_rng_state(), rtol=0, atol=0
            )
