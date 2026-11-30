"""Essential check1: cached alignment, episode boundaries and effective-space safety."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from scripts.encoders.transforms import ZcaTransform
from scripts.df.tests.helpers import implementation, fixture, features


class DataTests(unittest.TestCase):
    def test_cached_join_e0_actions_following_features_boundaries_and_transform(self):
        data = implementation("data")
        normalization = implementation("normalization")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            prepared = fixture(root)
            cache = features(root, prepared, "train")
            normalizer = normalization.fit_normalizer(prepared, std_floor=1e-8)
            dataset = data.SequenceDataset(prepared, cache, normalizer, horizon=2)
            episode_id = prepared.manifest["splits"]["train"][0]
            offset = prepared.manifest["episodes"][episode_id]["offset"]
            statistics = implementation("statistics")
            weights = statistics.window_weights(dataset)
            np.testing.assert_array_equal(weights[:4], [1, 2, 2, 1])
            self.assertEqual(int(weights.sum()), len(dataset) * 3)
            sample = dataset[0]
            self.assertEqual(set(sample), {"tokens", "e0", "metadata"})
            self.assertEqual(sample["tokens"].shape, (2, 138))
            self.assertEqual(sample["tokens"].dtype, np.float32)
            batch_tokens = data.model_tokens(sample)
            self.assertEqual(batch_tokens.shape, (3, 138))
            np.testing.assert_array_equal(batch_tokens[0, :10], np.zeros(10))
            np.testing.assert_array_equal(
                sample["e0"], np.full(128, episode_id * 10000)
            )
            np.testing.assert_array_equal(
                sample["tokens"][:, 10],
                [episode_id * 10000 + 5, episode_id * 10000 + 10],
            )
            decoded = normalizer.inverse(sample["tokens"][:, :10].reshape(2, 5, 2))
            np.testing.assert_allclose(
                decoded.reshape(10, 2),
                np.column_stack(
                    (np.arange(offset, offset + 10), -np.arange(offset, offset + 10))
                ),
                atol=2e-5,
            )
            self.assertEqual(dataset[1]["metadata"]["frame_indices"], (5, 10, 15))
            self.assertNotEqual(dataset[2]["metadata"]["episode_id"], episode_id)
            self.assertEqual(
                len(data.SequenceDataset(prepared, cache, normalizer, horizon=4)), 0
            )
            assets = implementation("artifacts")
            from scripts.encoders.artifacts import identity_digest

            report = {
                "eligible": True,
                "checkpoint_role": "final",
                "arm": "A",
                "seed": 0,
                "rho": 10,
                "checkpoint_sha256": cache.identity["checkpoint_sha256"],
                "config_hash": cache.identity["config_hash"],
                "effective_transform_sha256": None,
                "source_feature_caches": {"train": cache.digest},
                "protocol": {
                    "source": prepared.manifest["source"],
                    "manifest_digest": identity_digest(prepared.manifest),
                    "frame_policy": "phase0",
                    "train_rows": cache.identity["row_digest"],
                },
            }
            assets.validate_cache(
                cache,
                report,
                arm="A",
                encoder_seed=0,
                split="train",
                manifest=prepared.manifest,
                transform_path=None,
            )
            selected = {
                "selected": {"A": dict(report)},
                "repeat_config_hashes": {"A": report["config_hash"]},
            }
            assets.validate_selection_binding(
                selected,
                report,
                encoder_seed=0,
                config_hash=report["config_hash"],
                queue_selection_sha256=None,
                selection_sha256="7" * 64,
            )
            selected["selected"]["A"]["checkpoint_sha256"] = "8" * 64
            with self.assertRaisesRegex(ValueError, "selection|selected"):
                assets.validate_selection_binding(
                    selected,
                    report,
                    encoder_seed=0,
                    config_hash=report["config_hash"],
                    queue_selection_sha256=None,
                    selection_sha256="7" * 64,
                )
            with self.assertRaisesRegex(ValueError, "selection|selected"):
                assets.validate_selection_binding(
                    selected,
                    report,
                    encoder_seed=1,
                    config_hash=report["config_hash"],
                    queue_selection_sha256="8" * 64,
                    selection_sha256="7" * 64,
                )
            cache.identity["checkpoint_sha256"] = "9" * 64
            with self.assertRaisesRegex(ValueError, "checkpoint|identity"):
                assets.validate_cache(
                    cache,
                    report,
                    arm="A",
                    encoder_seed=0,
                    split="train",
                    manifest=prepared.manifest,
                    transform_path=None,
                )
            cache.identity["checkpoint_sha256"] = "1" * 64
            before = cache.features.copy()
            transform = ZcaTransform(
                np.ones(128, dtype=np.float32), np.eye(128, dtype=np.float32) * 2
            )
            effective = data.SequenceDataset(
                prepared,
                cache,
                normalizer,
                horizon=2,
                transform=transform,
                transform_sha256="3" * 64,
            )
            with patch(
                "scripts.data.loader.resize_rgb",
                side_effect=AssertionError("No image reads"),
            ), patch.object(
                prepared,
                "_open",
                side_effect=AssertionError("No per-window file opens"),
            ):
                np.testing.assert_array_equal(
                    effective[0]["e0"], (sample["e0"] - 1) * 2
                )
                np.testing.assert_array_equal(
                    effective[0]["e0"], (sample["e0"] - 1) * 2
                )
            np.testing.assert_array_equal(cache.features, before)
            cache.identity["effective_transform_sha256"] = "4" * 64
            with self.assertRaisesRegex(ValueError, "transform|raw"):
                data.SequenceDataset(
                    prepared,
                    cache,
                    normalizer,
                    horizon=2,
                    transform=transform,
                    transform_sha256="3" * 64,
                )
            cache.identity["effective_transform_sha256"] = None
            cache.ids = cache.ids[::-1].copy()
            with self.assertRaisesRegex(ValueError, "row|IDs|population"):
                data.SequenceDataset(prepared, cache, normalizer, horizon=2)
