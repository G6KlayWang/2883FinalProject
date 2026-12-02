import json

import pytest

from scripts.df.new_encoders.provenance import (
    GPU_UUIDS,
    RUNS,
    validate_authorization,
    validate_encoder_report,
    validate_gpu_assignment,
)
from scripts.df.new_encoders.assets import _encoder_run_metadata_matches


D_CHECKPOINT = "ac0b2db1d2f6e7793a17d1d387685cd5986458dced12727b8a2ac766993b58bb"


def test_only_the_pinned_gate_failed_d_checkpoint_gets_the_exception():
    encoder_run = {
        "checkpoint_sha256": D_CHECKPOINT,
        "config_hash": "92095161dc9f1ef2795ffddda992a5da7fe572c49c805ba706b75fde558a630b",
        "evaluation_eligible": False,
        "encoder_revision": "b6f533fa665091ed8d923f95446aaad97faac373",
    }
    report = {
        "status": "completed",
        "run_id": "D-rho10-seed0",
        "arm": "D",
        "seed": 0,
        "rho": 10.0,
        "checkpoint_role": "final",
        "checkpoint_sha256": D_CHECKPOINT,
        "config_hash": encoder_run["config_hash"],
        "eligible": False,
        "gate": {"eligible": False},
    }

    result = validate_encoder_report("D-seed0", encoder_run, report)

    assert result["encoder_eligible"] is False
    assert result["eligibility_exception"]["checkpoint_sha256"] == D_CHECKPOINT

    other_run = {**encoder_run, "checkpoint_sha256": "0" * 64}
    other_report = {**report, "checkpoint_sha256": "0" * 64}
    with pytest.raises(ValueError, match="input map identity mismatch"):
        validate_encoder_report("D-seed0", other_run, other_report)


def test_production_authorization_binds_exact_three_runs_and_assets(tmp_path):
    receipt = {
        "version": 1,
        "permission": "df003-deg-200k",
        "plan_sha256": "4f837dd00f0c1f383cecc636a2915d703440ebba80eab6a7f773b5e399f3c746",
        "code_revision": "a" * 40,
        "recipe_digest": "b" * 64,
        "assets_sha256": "c" * 64,
        "run_ids": list(RUNS),
        "target_updates": 200_000,
        "encoder_checkpoint_sha256": {
            run_id: record["checkpoint_sha256"] for run_id, record in RUNS.items()
        },
        "gpu_uuid_by_run": GPU_UUIDS,
    }
    path = tmp_path / "authorization.json"
    path.write_text(json.dumps(receipt))

    loaded = validate_authorization(
        path,
        code_revision=receipt["code_revision"],
        recipe_digest=receipt["recipe_digest"],
        assets_sha256=receipt["assets_sha256"],
        run_id="D-seed0",
    )

    assert loaded == receipt
    receipt["run_ids"] = ["A-seed0"]
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="authorization"):
        validate_authorization(
            path,
            code_revision="a" * 40,
            recipe_digest="b" * 64,
            assets_sha256="c" * 64,
            run_id="D-seed0",
        )
    with pytest.raises(ValueError, match="GPU assignment"):
        validate_gpu_assignment("D-seed0", GPU_UUIDS["E-seed0"])


def test_encoder_run_files_bind_checkpoint_identity_at_top_level():
    checkpoint_identity = {
        "config_hash": "config-digest",
        "run_identity": {"code_revision": "encoder-revision", "run_id": "D"},
    }
    run_state = {
        "config_hash": "config-digest",
        "run_identity": checkpoint_identity["run_identity"],
        "completed_updates": 30_000,
    }
    run_record = {
        "config_hash": "config-digest",
        "run_identity": checkpoint_identity["run_identity"],
        "config": {"arm": "D"},
    }

    assert _encoder_run_metadata_matches(run_state, checkpoint_identity)
    assert _encoder_run_metadata_matches(run_record, checkpoint_identity)
    assert not _encoder_run_metadata_matches(
        {**run_state, "config_hash": "other-config"}, checkpoint_identity
    )
    assert not _encoder_run_metadata_matches(
        {**run_record, "run_identity": {"run_id": "wrong-run"}},
        checkpoint_identity,
    )
