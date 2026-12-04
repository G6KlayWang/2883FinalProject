"""Strict read-only lineage checks for the separately versioned LEWM evaluator."""

from pathlib import Path
import json
import hashlib
import subprocess

from scripts.lewm.config import RECIPE, RUN_IDS, recipe_digest, update_budget


TRAINING_REVISION = "e327541783863f3d0d5c8056adba4278a76d66a6"
EVALUATION_BASE = TRAINING_REVISION
ALLOWED_DELTA = {
    "scripts/lewm/evaluate.py",
    "scripts/lewm/evaluation_provenance.py",
    "scripts/lewm/tests/test_evaluation.py",
}


def validate_validation_dataset_identity(stored: dict, current: dict) -> None:
    """Bind the trained W4 validation cache to the fixed W10 evaluation windows."""
    invariant_keys = {
        "feature_manifest_sha256",
        "normalizer_digest",
        "transform_sha256",
        "stride",
        "split",
        "sampling",
    }
    if not isinstance(stored, dict) or not isinstance(current, dict):
        raise ValueError("LEWM validation dataset identity is missing")
    if (
        not invariant_keys.issubset(stored)
        or not invariant_keys.issubset(current)
        or any(stored[key] != current[key] for key in invariant_keys)
        or stored.get("horizon") != 3
        or stored.get("windows") != 18_988
        or current.get("horizon") != 9
        or current.get("windows") != 13_534
        or current["stride"] != 1
        or current["split"] != "validation"
        or current["sampling"] != "uniform-windows-drop-last"
    ):
        raise ValueError("LEWM validation cache lineage or fixed window identity changed")


def verify_evaluation_source(revision: str) -> None:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if head != revision:
        raise ValueError("LEWM evaluation revision differs from checkout HEAD")
    changed = set(
        subprocess.check_output(
            ["git", "diff", "--name-only", EVALUATION_BASE + "...HEAD"],
            text=True,
        ).splitlines()
    )
    if changed != ALLOWED_DELTA:
        raise ValueError("LEWM evaluation source delta differs from declared files")
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all"], text=True
    )
    if status.strip():
        raise ValueError("LEWM evaluation requires a clean immutable checkout")
    changed_training = subprocess.check_output(
        [
            "git",
            "diff",
            "--name-only",
            TRAINING_REVISION,
            revision,
            "--",
            "scripts/lewm",
        ],
        text=True,
    )
    if set(changed_training.splitlines()) - ALLOWED_DELTA:
        raise ValueError("LEWM training source differs from the approved revision")


def validate_final_training_artifacts(
    *,
    run_id: str,
    code_revision: str,
    assets_sha256: str,
    checkpoint_sha256: str,
    state: dict,
    report: dict,
    ledger: dict,
    run_record: dict,
    identity_sha256: str,
    checkpoint_path: Path | None = None,
) -> dict:
    """Require the committed final epoch-100 artifact and matching ledgers."""
    if run_id not in RUN_IDS or code_revision != TRAINING_REVISION:
        raise ValueError("LEWM run or original training revision is not approved")
    identity = state.get("identity")
    budget = update_budget(RECIPE["data"]["train_windows_expected"])
    expected_budget = budget["total_updates"]
    if not isinstance(identity, dict):
        raise ValueError("LEWM checkpoint identity is missing")
    run_identity = identity
    identity_fields = {
        "run_id": run_id,
        "code_revision": TRAINING_REVISION,
        "recipe_digest": recipe_digest(),
        "assets_index_sha256": assets_sha256,
    }
    if any(run_identity.get(key) != value for key, value in identity_fields.items()):
        raise ValueError("LEWM checkpoint training identity mismatch")
    if identity.get("run_identity_sha256") != identity_sha256:
        raise ValueError("LEWM checkpoint identity digest differs from training report")
    identity_payload = dict(identity)
    identity_payload.pop("run_identity_sha256", None)
    actual_identity_sha256 = hashlib.sha256(
        json.dumps(identity_payload, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    if actual_identity_sha256 != identity_sha256:
        raise ValueError("LEWM checkpoint identity digest does not verify")
    if (
        state.get("checkpoint_version") != 1
        or state.get("kind") != "lewm-frozen-feature-predictor"
        or state.get("recipe") != RECIPE
        or state.get("completed_updates") != expected_budget
        or state.get("epoch") != 100
        or state.get("batch_cursor") != 0
        or ledger.get("identity") != identity
        or run_record.get("identity") != identity
        or ledger.get("status") != "completed"
        or ledger.get("completed_updates") != expected_budget
        or ledger.get("epoch") != 100
        or ledger.get("last_checkpoint_sha256") != checkpoint_sha256
        or run_record.get("recipe") != RECIPE
        or run_record.get("recipe_digest") != recipe_digest()
    ):
        raise ValueError("LEWM final checkpoint/state/ledger identity mismatch")
    if (
        report.get("status") != "completed"
        or report.get("run_id") != run_id
        or report.get("code_revision") != TRAINING_REVISION
        or report.get("recipe_digest") != recipe_digest()
        or report.get("identity_sha256") != identity_sha256
        or report.get("assets_sha256") != assets_sha256
        or report.get("completed_updates") != expected_budget
        or report.get("update_budget") != budget
        or report.get("checkpoint_role") != "final"
        or report.get("checkpoint_sha256") != checkpoint_sha256
        or report.get("encoder_assets") != identity.get("encoder_assets")
    ):
        raise ValueError("LEWM training report is not the final reviewed run")
    if checkpoint_path is not None:
        if (
            checkpoint_path.name != "epoch-100.pt"
            or Path(report.get("checkpoint_path", "")).resolve()
            != checkpoint_path.resolve()
            or Path(ledger.get("last_checkpoint_path", "")).resolve()
            != (checkpoint_path.parent / "latest.pt").resolve()
        ):
            raise ValueError("LEWM final checkpoint path differs from its report/ledger")
    return identity
