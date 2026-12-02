from pathlib import Path

import numpy as np
import pytest

from scripts.df.diffusion import DiffusionSchedule
from scripts.planning import baseline
from scripts.df.new_encoders.evaluation_provenance import (
    validate_checkpoint_target,
    validate_dataset_split,
)


def test_diffusion_schedule_is_constructed_with_fixed_keyword_parameters():
    schedule = DiffusionSchedule(timesteps=1000, sampling_steps=50)

    assert schedule.timesteps == 1000
    assert schedule.sampling_steps == 50


def test_copy_last_adapter_decodes_features_before_pose_scoring(monkeypatch):
    class Dataset:
        split = "validation"
        horizon = 9
        prepared = object()

        def __len__(self):
            return 1

        def __getitem__(self, index):
            assert index == 0
            tokens = np.zeros((9, 138), dtype=np.float32)
            tokens[0, 10:] = 2.0
            tokens[1, 10:] = 3.0
            tokens[2:, 10:] = 99.0
            return {
                "tokens": tokens,
                "metadata": {"episode_id": 7, "frame_indices": tuple(range(10))},
            }

    class Reader:
        def __init__(self, prepared, purpose):
            assert purpose == "evaluation"

        def read(self, episode_id, frames):
            assert episode_id == 7
            assert len(frames) == 4
            return {"state": np.tile([20, 20, 2, 4, 0, 0, 0], (4, 1))}

    class Probe:
        scaling = type("Scaling", (), {"target_variance": np.ones(6)})()

        def predict(self, features):
            count = len(features)
            return np.tile([2, 2, 0, 1, 2, 2], (count, 1)).astype(np.float64)

    monkeypatch.setattr(baseline, "MeasurementReader", Reader)
    report = baseline.copy_last_prediction(Dataset(), probe=Probe(), indices=[0])

    assert report["windows"] == 1
    assert report["context_token"] == 1
    assert report["horizons"]["1"]["feature_mse_within_arm_diagnostic"] == 1.0
    assert "copy_last_pose" in report["horizons"]["1"]
    assert report["horizons"]["1"]["copy_last_pose"]["score"] is not None


def test_checkpoint_target_only_accepts_declared_run_milestones():
    assert (
        validate_checkpoint_target(Path("/runs/D-seed0/step-150000.pt"), "D-seed0")
        == 150_000
    )

    with pytest.raises(ValueError):
        validate_checkpoint_target(Path("/runs/A-seed0/step-150000.pt"), "A-seed0")
    with pytest.raises(ValueError):
        validate_checkpoint_target(Path("/runs/D-seed0/step-175000.pt"), "D-seed0")


def test_train_and_validation_identities_share_only_required_normalizer():
    train = {"split": "train", "normalizer_digest": "shared"}
    validation = {"split": "validation", "normalizer_digest": "shared"}
    validate_dataset_split(train, validation)

    with pytest.raises(ValueError):
        validate_dataset_split(train, {"split": "validation"})
    with pytest.raises(ValueError):
        validate_dataset_split(
            train, {"split": "validation", "normalizer_digest": "other"}
        )
