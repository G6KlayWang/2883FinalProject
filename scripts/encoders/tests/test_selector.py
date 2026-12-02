import numpy as np
import pytest

from scripts.encoders.selector import (
    _validate_control_encoder_identity,
    score_distractor_selection,
)


def test_selector_picks_and_ranks_only_the_63_recorded_distractors():
    candidates = [
        {"candidate_index": index, "label": "E" if index == 0 else "D"}
        for index in range(68)
    ]
    distances = np.arange(68, dtype=np.float64)
    distances[66] = -100.0  # noisy candidates and hold are not eligible
    physical = np.arange(68, dtype=np.float64)[::-1]

    result = score_distractor_selection(candidates, distances, physical)

    assert result["selected_candidate_index"] == 1
    assert result["selected_candidate_label"] == "D"
    assert result["selected_physical_rank_among_63"] == 63.0
    assert result["spearman_true_feature_vs_physical_distance_among_63"] == -1.0


@pytest.mark.parametrize(
    ("field", "wrong_value"),
    [("encoder_seed", 1), ("encoder_run_id", "A-selected-seed1")],
)
def test_control_identity_rejects_wrong_seed_or_encoder_run(field, wrong_value):
    identity = {
        "arm": "A",
        "encoder_seed": 0,
        "encoder_run_id": "A-rho10-seed0",
        "encoder_checkpoint_sha256": "a" * 64,
    }
    identity[field] = wrong_value

    with pytest.raises(ValueError, match="Archived control encoder identity mismatch"):
        _validate_control_encoder_identity(identity, "A-seed0")
