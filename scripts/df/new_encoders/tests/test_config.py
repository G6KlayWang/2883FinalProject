import json
from argparse import Namespace
from pathlib import Path

import pytest

from scripts.df.new_encoders.config import load_deg200k_config
from scripts.df.new_encoders.train import validate_mode


def test_df003_config_changes_only_budget_and_checkpoint_retention(tmp_path):
    source = "scripts/df/new_encoders/configs/deg200k.json"
    config = load_deg200k_config(source)

    assert config.max_updates == 200_000
    assert config.keep_checkpoints == 41
    assert config.learning_rate == 5e-4
    assert config.warmup_updates == 2_500
    assert config.batch_size == 1_024
    assert config.profile == "df003-deg-200k"

    value = json.loads(Path(source).read_text())
    value["learning_rate"] = 1e-3
    altered = tmp_path / "altered.json"
    altered.write_text(json.dumps(value))
    with pytest.raises(
        ValueError, match="only the update target and retention may differ"
    ):
        load_deg200k_config(altered)


def test_training_modes_allow_only_eight_update_smoke_or_full_target(tmp_path):
    config = load_deg200k_config(Path("scripts/df/new_encoders/configs/deg200k.json"))
    smoke = Namespace(
        smoke=True,
        run_id="D-seed0",
        stop_at=8,
        authorization=None,
        prediction_check=True,
        output=tmp_path / "smoke" / "D-seed0",
    )
    validate_mode(smoke, config, "c" * 64)

    partial = Namespace(**{**vars(smoke), "smoke": False, "stop_at": 100_000})
    with pytest.raises(ValueError, match="fresh to 200000"):
        validate_mode(partial, config, "c" * 64)
