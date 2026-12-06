"""Small CPU fixtures for the portable data, core numerics and continuation."""

import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
import h5py
import numpy as np
import torch
from scripts.common import (
    save_checkpoint,
    rng_state,
    restore_rng,
    validate_representation,
)
from scripts.data.loader import PreparedData, window_count
from scripts.df.data import SequenceDataset
from scripts.df.normalization import fit_normalizer
from scripts.encoders.feature_cache import FeatureCache
from scripts.encoders.losses import encoder_loss
from scripts.encoders.rng import RandomStreams, keyed_seed
from scripts.encoders.transforms import fit_zca
from scripts.df.diffusion import DiffusionSchedule, noise_batch
from scripts.df.model import CausalTransformer
from scripts.lewm.data import teacher_forced_batch, pack_sequence_dataset
from scripts.lewm.rollout import sliding_rollout
from scripts.lewm.planning.cem import optimize, population_noise, warm_start
from scripts.ranking.scores import _rank
from scripts.ranking.noise import variance_split


class ScienceFixtures(unittest.TestCase):
    def test_episode_alignment_and_train_only_scale(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "tiny.h5"
            length = 51
            with h5py.File(path, "w") as handle:
                handle["ep_len"] = np.full(3, length, dtype=np.int64)
                handle["ep_offset"] = np.arange(3, dtype=np.int64) * length
                states = np.zeros((3 * length, 7), dtype=np.float32)
                states[:, 0] = np.repeat(np.arange(3), length)
                handle["state"] = states
                actions = (
                    np.arange(3 * length * 2, dtype=np.float32).reshape(-1, 2) / 100
                )
                handle["action"] = actions
                handle.create_dataset(
                    "pixels", shape=(3 * length, 224, 224, 3), dtype="u1", fillvalue=0
                )
            config = {
                "episodes": [
                    {"episode_id": i, "offset": i * length, "length": length}
                    for i in range(3)
                ],
                "splits": {"train": [0], "validation": [1], "test": [2]},
            }
            prepared = PreparedData(path, config)
            normalizer = fit_normalizer(prepared, std_floor=1e-8)
            self.assertTrue(
                np.allclose(normalizer.mean, actions[:50].mean(0, dtype=np.float64))
            )
            cache = root / "cache"
            cache.mkdir()
            ids = prepared.population("train")
            values = np.tile(np.arange(len(ids), dtype=np.float32)[:, None], (1, 128))
            np.save(cache / "features.npy", values)
            np.save(cache / "ids.npy", ids)
            (cache / "config.json").write_text(
                json.dumps({"split": "train", "arm": "C"})
            )
            windows = SequenceDataset(
                prepared, FeatureCache(cache, "train"), normalizer, horizon=3
            )
            packed = pack_sequence_dataset(windows)
            for index in (0, len(windows) - 1):
                sample = windows[index]
                expected = teacher_forced_batch(sample["e0"], sample["tokens"])
                self.assertTrue(
                    all(
                        torch.equal(a, b)
                        for a, b in zip(packed.batch([index]), expected)
                    )
                )
            self.assertEqual(len(windows), 8)
            self.assertEqual(window_count(51, 9, 1), 2)
            bad = {
                **config,
                "splits": {"train": [0, 1], "validation": [1], "test": [2]},
            }
            with self.assertRaises(ValueError):
                PreparedData(path, bad)
            with self.assertRaises(ValueError):
                fit_zca(
                    np.random.default_rng(0).normal(size=(256, 128)),
                    split="validation",
                    eigenvalue_floor=1e-8,
                )

    def test_regularizer_sampler_scoring_and_rollout_fixtures(self):
        windows = SimpleNamespace(
            cache=SimpleNamespace(config={"arm": "A", "seed": 0}),
            transform=None,
            identity={"arm": "A", "effective_transform": False, "feature_dim": 128},
        )
        with self.assertRaises(ValueError):
            validate_representation(windows, encoder_config={"arm": "B", "seed": 0})
        with self.assertRaises(ValueError):
            validate_representation(
                windows,
                probe=SimpleNamespace(
                    representation={
                        "arm": "A",
                        "feature_dim": 128,
                        "feature_space": "C-ZCA",
                    }
                ),
            )
        seed_table = json.loads(
            (Path(__file__).resolve().parents[1] / "encoders/seeds.json").read_text()
        )
        self.assertEqual(keyed_seed(0, "directions"), seed_table["0/directions"])
        z = torch.linspace(-1, 1, 32 * 128).reshape(32, 128)
        for arm in ("A", "B", "C", "Aprime", "D", "E", "G"):
            rho = 4 * 0.05 / 0.95 if arm == "Aprime" else 10.0
            first = encoder_loss(
                z, z.flip(0), arm, rho, RandomStreams(0), "common", projections=8
            )
            second = encoder_loss(
                z, z.flip(0), arm, rho, RandomStreams(0), "common", projections=8
            )
            self.assertTrue(all(torch.equal(first[key], second[key]) for key in first))
        self.assertEqual(_rank(np.asarray([1.0, 1.0, 3.0]), 0), 1.5)
        split = variance_split(np.ones((8, 68)))
        self.assertIsNone(split["rho_1"])

        class AddAction:
            def __call__(self, features, actions):
                return features + actions[..., :1]

        result = sliding_rollout(
            AddAction(),
            torch.zeros((1, 2, 128)),
            torch.ones((1, 1, 10)),
            torch.tensor([2.0, 3.0, 4.0, 5.0, 6.0])[None, :, None].expand(1, 5, 10),
        )
        self.assertEqual(result[0, :, 0].tolist(), [2.0, 5.0, 9.0, 14.0, 20.0])
        noise = population_noise(42)
        plan, _ = optimize(
            lambda action: (action[:, 0, 0] - 0.25).square(),
            noise,
            warm_start(None, device="cpu"),
        )
        self.assertLess(abs(float(plan[0, 0]) - 0.25), 0.01)

    def test_optimizer_rng_checkpoint_continuation(self):
        torch.manual_seed(0)
        model = CausalTransformer(width=8, layers=1, heads=2, feedforward=16)
        schedule = DiffusionSchedule()
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, foreach=False)
        generators = {
            name: torch.Generator().manual_seed(seed)
            for name, seed in [("levels", 1701), ("noise", 2701)]
        }
        clean = torch.linspace(-1, 1, 2 * 10 * 138).reshape(2, 10, 138)

        def step():
            optimizer.zero_grad()
            noisy, levels = noise_batch(
                clean, schedule, generators["levels"], generators["noise"]
            )
            loss = schedule.loss(model(noisy, levels), clean, levels)["total"]
            loss.backward()
            optimizer.step()

        step()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "step.pt"
            save_checkpoint(
                path,
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "generators": {key: g.get_state() for key, g in generators.items()},
                    "rng": rng_state(),
                },
            )
            step()
            expected = {k: v.clone() for k, v in model.state_dict().items()}
            saved = torch.load(path, map_location="cpu", weights_only=False)
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            for key, generator in generators.items():
                generator.set_state(saved["generators"][key])
            restore_rng(saved["rng"])
            step()
            self.assertTrue(
                all(
                    torch.equal(value, expected[key])
                    for key, value in model.state_dict().items()
                )
            )


if __name__ == "__main__":
    unittest.main()
