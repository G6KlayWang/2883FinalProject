import pytest

from scripts.ranking.summarize import triage_authorizes_cem


def test_cem_triage_uses_inclusive_6_4_median_threshold():
    assert triage_authorizes_cem(6.4) is True
    assert triage_authorizes_cem(6.400001) is False

    with pytest.raises(ValueError, match="finite"):
        triage_authorizes_cem(float("nan"))
