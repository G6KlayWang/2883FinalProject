import unittest

from scripts.df.extension.provenance import (
    EXTENSION_TRAINING_REVISION,
    validate_split_compatible_dataset_identity,
)


class EvaluationProvenanceTests(unittest.TestCase):
    def test_validation_split_uses_training_normalizer_without_identity_equality(self):
        training_identity = {
            "feature_manifest_sha256": "train-cache",
            "normalizer_digest": "shared-normalizer",
            "transform_sha256": "saved-transform",
            "horizon": 9,
            "stride": 1,
            "split": "train",
            "windows": 282_093,
            "sampling": "uniform-windows-drop-last",
        }
        validation_identity = {
            **training_identity,
            "feature_manifest_sha256": "validation-cache",
            "split": "validation",
            "windows": 13_534,
        }

        validate_split_compatible_dataset_identity(
            training_identity, validation_identity
        )
        self.assertEqual(
            EXTENSION_TRAINING_REVISION, "82472474de1e62b3ff0b5e754fc1c4777036868a"
        )

        changed_normalizer = {**validation_identity, "normalizer_digest": "other"}
        with self.assertRaisesRegex(ValueError, "normalizer"):
            validate_split_compatible_dataset_identity(
                training_identity, changed_normalizer
            )

        missing_normalizer = dict(validation_identity)
        del missing_normalizer["normalizer_digest"]
        with self.assertRaisesRegex(ValueError, "normalizer"):
            validate_split_compatible_dataset_identity(
                training_identity, missing_normalizer
            )

        missing_training_normalizer = dict(training_identity)
        del missing_training_normalizer["normalizer_digest"]
        with self.assertRaisesRegex(ValueError, "normalizer"):
            validate_split_compatible_dataset_identity(
                missing_training_normalizer, validation_identity
            )

        wrong_split = {**validation_identity, "split": "train"}
        with self.assertRaisesRegex(ValueError, "split"):
            validate_split_compatible_dataset_identity(training_identity, wrong_split)


if __name__ == "__main__":
    unittest.main()
