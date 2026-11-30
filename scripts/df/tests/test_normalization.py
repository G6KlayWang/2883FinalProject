"""Essential check2: unique training-action stats, no validation fit and roundtrip."""

from contextlib import contextmanager
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scripts.df.tests.helpers import implementation, fixture


class NormalizationTests(unittest.TestCase):
    def test_unique_complete_training_actions_only_shared_roundtrip_and_floor(self):
        normalization = implementation("normalization")
        with tempfile.TemporaryDirectory() as folder:
            prepared = fixture(Path(folder))
            expected = []
            for episode_id in prepared.manifest["splits"]["train"]:
                ep = prepared.manifest["episodes"][episode_id]
                count = (ep["length"] - 1) // 5 * 5
                rows = np.arange(ep["offset"], ep["offset"] + count)
                expected.append(np.column_stack((rows, -rows)))
            values = np.concatenate(expected).astype(np.float64)
            fitted = normalization.fit_normalizer(prepared, std_floor=1e-8)
            np.testing.assert_allclose(fitted.mean, values.mean(0), rtol=1e-14)
            np.testing.assert_allclose(fitted.std, values.std(0), rtol=1e-14)
            self.assertEqual(fitted.count, len(values))
            outliers = np.array([[1000, -1000], [-99, 12]], dtype=np.float32)
            np.testing.assert_allclose(
                fitted.inverse(fitted.apply(outliers)), outliers, atol=3e-5
            )
            path = Path(folder) / "normalizer.json"
            fitted.save(path)
            restored = normalization.ActionNormalizer.load(path, fitted.identity)
            np.testing.assert_array_equal(
                fitted.apply(outliers), restored.apply(outliers)
            )

            # Only train slices may be read; no pixels, state or holdout actions.
            class OnlyTraining:
                def __getitem__(self, indices):
                    rows = np.arange(indices.start, indices.stop)
                    allowed = set(values[:, 0].astype(int))
                    if not set(rows).issubset(allowed):
                        raise AssertionError("Holdout/tail read")
                    return np.full((len(rows), 2), 7.0, dtype=np.float32)

            @contextmanager
            def action_only():
                yield {"action": OnlyTraining()}

            prepared._open = action_only
            constant = normalization.fit_normalizer(prepared, std_floor=0.01)
            np.testing.assert_array_equal(constant.mean, [7, 7])
            np.testing.assert_array_equal(constant.std, [0.01, 0.01])
            with self.assertRaisesRegex(ValueError, "floor"):
                normalization.fit_normalizer(prepared, std_floor=0)
