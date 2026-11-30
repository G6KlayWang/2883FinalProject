"""Copy-last reference reuses effective features and the fixed validation join."""

import importlib
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from scripts.data.tests.fixtures import make_dataset, DOWNLOAD
from scripts.data.schema import inspect_file
from scripts.data.splits import build_manifest
from scripts.data.loader import PreparedData
from scripts.df.tests.helpers import features
from scripts.df.normalization import fit_normalizer
from scripts.df.data import SequenceDataset
from scripts.encoders.transforms import ZcaTransform
from scripts.encoders.probes import FittedProbe, Scaling


class BaselineTests(unittest.TestCase):
    def test_copy_token_one_all_horizons_in_effective_space_without_refitting(self):
        self.assertTrue(
            Path("scripts/planning/baseline.py").exists(), "Copy-last baseline missing"
        )
        baseline = importlib.import_module("scripts.planning.baseline")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = make_dataset(root / "source.h5", (46,) * 20)
            prepared = PreparedData(
                source, build_manifest(inspect_file(source), DOWNLOAD, "synthetic")
            )
            cache = features(root, prepared, "validation")
            normalizer = fit_normalizer(prepared, std_floor=1e-8)
            transform = ZcaTransform(
                np.ones(128, dtype=np.float32), np.eye(128, dtype=np.float32) * 2
            )
            data = SequenceDataset(
                prepared,
                cache,
                normalizer,
                horizon=9,
                transform=transform,
                transform_sha256="c" * 64,
            )
            scaling = Scaling(np.zeros(128), np.ones(128), np.zeros(6), np.ones(6))
            params = torch.zeros((129, 6), dtype=torch.float64)
            params[0] = 1
            probe = FittedProbe("linear", scaling, params, {}, [])
            before = data.features.copy()
            report = baseline.copy_last_prediction(data, probe=probe, indices=[0])
            self.assertEqual(report["windows"], 1)
            self.assertEqual(report["context_token"], 1)
            for horizon, expected in ((1, 100), (2, 400), (4, 1600), (8, 6400)):
                row = report["horizons"][str(horizon)]
                self.assertAlmostEqual(
                    row["feature_mse_within_arm_diagnostic"], expected
                )
                self.assertIn("copy_last_pose", row)
                self.assertIn("true_feature_probe_baseline", row)
                self.assertEqual(row["copy_last_pose"]["rows"], 1)
            np.testing.assert_array_equal(data.features, before)
            with self.assertRaisesRegex(ValueError, "validation"):
                baseline.copy_last_prediction(data, probe=probe, indices=[])
