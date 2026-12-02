"""Read-only provenance checks for DF-003 post-training evaluation."""

from pathlib import Path
import json
import subprocess

from scripts.data.file_io import sha256_file
from scripts.encoders.artifacts import identity_digest
from scripts.df.extension.provenance import (
    validate_split_compatible_dataset_identity,
)
from scripts.encoders.checkpoints import load_checkpoint
from scripts.df.new_encoders.config import load_deg200k_config, TARGET_UPDATES

TRAINING_REVISION = "c3539f859010c0f926b198829b0b667711fb5369"
SOURCE_BASE = TRAINING_REVISION
RUN_IDS = ("D-seed0", "E-seed0", "G-seed0")
ALLOWED_DELTA = {
    "scripts/df/new_encoders/evaluate.py",
    "scripts/df/new_encoders/evaluation_provenance.py",
    "scripts/df/new_encoders/tests/test_evaluation_adapters.py",
}
CHECKPOINT_UPDATES = (50_000, 100_000, 150_000, 200_000)


def validate_checkpoint_target(checkpoint_path: Path, run_id: str) -> int:
    checkpoint_path = Path(checkpoint_path)
    try:
        update = int(checkpoint_path.stem.removeprefix("step-"))
    except ValueError as error:
        raise ValueError("DF-003 checkpoint filename has no update count") from error
    if (
        run_id not in RUN_IDS
        or checkpoint_path.name != f"step-{update:06d}.pt"
        or checkpoint_path.parent.name != run_id
        or update not in CHECKPOINT_UPDATES
    ):
        raise ValueError("DF-003 checkpoint must be a declared D/E/G milestone")
    return update


def verify_evaluation_source(revision: str) -> None:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if head != revision:
        raise ValueError("DF-003 evaluator revision differs from checkout HEAD")
    changed = set(
        subprocess.check_output(
            ["git", "diff", "--name-only", SOURCE_BASE + "...HEAD"], text=True
        ).splitlines()
    )
    if changed != ALLOWED_DELTA:
        raise ValueError("DF-003 evaluator source delta differs from reviewed files")
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all"], text=True
    )
    if status.strip():
        raise ValueError("DF-003 evaluation requires a clean reviewed checkout")


def validate_checkpoint(
    checkpoint_path: Path,
    *,
    run_id: str,
    assets_path: Path,
    config_path: Path,
    expected_update: int,
) -> tuple[dict, dict]:
    """Validate a retained milestone against the completed 200k run record."""
    checkpoint_path = Path(checkpoint_path).resolve()
    assets_path = Path(assets_path).resolve()
    config = load_deg200k_config(config_path)
    if validate_checkpoint_target(checkpoint_path, run_id) != expected_update:
        raise ValueError("DF-003 requested checkpoint update differs from filename")

    assets = json.loads(assets_path.read_text())
    assets_digest = sha256_file(assets_path)
    assets_identity = dict(assets)
    saved_assets_identity = assets_identity.pop("identity_sha256", None)
    if (
        not saved_assets_identity
        or assets.get("df_training_revision") != TRAINING_REVISION
        or identity_digest(assets_identity) != saved_assets_identity
    ):
        raise ValueError("DF-003 assets identity or training revision changed")
    run = assets.get("runs", {}).get(run_id)
    if (
        not isinstance(run, dict)
        or run.get("encoder_feature_space") != "raw-projector-output"
    ):
        raise ValueError("DF-003 run is missing its bound raw encoder feature identity")

    run_dir = checkpoint_path.parent
    state = load_checkpoint(checkpoint_path)
    checkpoint_digest = sha256_file(checkpoint_path)
    final_path = run_dir / f"step-{TARGET_UPDATES:06d}.pt"
    final_digest = sha256_file(final_path)
    ledger = json.loads((run_dir / "run_state.json").read_text())
    record = json.loads((run_dir / "run_record.json").read_text())
    report_path = run_dir / "training_report.json"
    report = json.loads(report_path.read_text())
    final_state = load_checkpoint(final_path)
    identity = state.get("identity")
    expected_identity = record.get("identity")
    run_identity = identity.get("run", {}) if isinstance(identity, dict) else {}
    assets_run_identity = {
        "encoder_checkpoint_sha256": run.get("encoder_checkpoint_sha256"),
        "encoder_config_hash": run.get("encoder_config_hash"),
        "encoder_code_revision": run.get("encoder_code_revision"),
        "encoder_eligibility_exception": run.get("eligibility_exception"),
    }
    report_run = report.get("run_id")
    if (
        not isinstance(identity, dict)
        or not isinstance(expected_identity, dict)
        or state.get("kind") != "diffusion-forcing"
        or identity != expected_identity
        or final_state.get("identity") != expected_identity
        or state.get("config") != config.to_dict()
        or final_state.get("config") != config.to_dict()
        or identity.get("recipe") != config.digest()
        or run_identity.get("run_id") != run_id
        or run_identity.get("code_revision") != TRAINING_REVISION
        or run_identity.get("assets_index_sha256") != assets_digest
        or any(
            run_identity.get(key) != value for key, value in assets_run_identity.items()
        )
        or identity.get("dataset", {}).get("split") != "train"
        or identity.get("dataset", {}).get("normalizer_digest")
        != assets.get("normalizer_digest")
        or any(
            state.get(key) != expected_update
            for key in (
                "completed_updates",
                "attempted_updates",
                "sampler_next_update",
                "scheduler_next_update",
            )
        )
        or state.get("checkpoint_role")
        != ("final" if expected_update == TARGET_UPDATES else "intermediate")
        or any(
            final_state.get(key) != TARGET_UPDATES
            for key in (
                "completed_updates",
                "attempted_updates",
                "sampler_next_update",
                "scheduler_next_update",
            )
        )
        or final_state.get("checkpoint_role") != "final"
        or ledger.get("identity") != expected_identity
        or ledger.get("completed_updates") != TARGET_UPDATES
        or ledger.get("attempted_updates") != TARGET_UPDATES
        or ledger.get("last_checkpoint_name") != final_path.name
        or ledger.get("last_checkpoint_sha256") != final_digest
        or record.get("config") != config.to_dict()
        or report.get("status") != "completed"
        or report_run != run_id
        or report.get("code_revision") != TRAINING_REVISION
        or report.get("config_hash") != config.digest()
        or report.get("assets_sha256") != assets_digest
        or report.get("completed_updates") != TARGET_UPDATES
        or report.get("attempted_updates") != TARGET_UPDATES
        or report.get("checkpoint_sha256") != final_digest
        or report.get("checkpoint_role") != "final"
        or Path(report.get("checkpoint_path", "")).resolve() != final_path.resolve()
        or report.get("encoder_checkpoint_sha256")
        != run.get("encoder_checkpoint_sha256")
        or report.get("encoder_config_hash") != run.get("encoder_config_hash")
        or report.get("encoder_code_revision") != run.get("encoder_code_revision")
        or report.get("dataset_identity") != identity.get("dataset")
    ):
        raise ValueError("DF-003 milestone/final checkpoint provenance mismatch")

    training = {
        "run_id": run_id,
        "training_revision": TRAINING_REVISION,
        "evaluation_revision": None,
        "checkpoint_update": expected_update,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_digest,
        "checkpoint_role": state["checkpoint_role"],
        "final_checkpoint_sha256": final_digest,
        "final_training_report_sha256": sha256_file(report_path),
        "config_digest": config.digest(),
        "assets_sha256": assets_digest,
        "training_identity": identity,
    }
    return state, training


def validate_dataset_split(training_identity: dict, evaluation_identity: dict) -> None:
    """Require the shared action normalizer without equating train/validation rows."""
    validate_split_compatible_dataset_identity(training_identity, evaluation_identity)
