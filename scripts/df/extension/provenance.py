"""Narrow source and authorization checks for DF-EXT-001 only."""

import json
from pathlib import Path
import subprocess

from scripts.df.extension.continuation import ExtensionConfig


PARENT_TRAINING_REVISION = "cd3ced5140fd7a14b696bac8d6e17d46bc7d3e7b"
RANKING_REVISION = "8a9c4b0efd182c7a516eccb9c1cda3650d4f74f6"
EXTENSION_TRAINING_REVISION = "82472474de1e62b3ff0b5e754fc1c4777036868a"
RUN_IDS = ("A-seed0", "B-seed0", "C-seed0")


def _changed_paths(base: str, revision: str, paths: list[str]) -> set[str]:
    output = subprocess.check_output(
        ["git", "diff", "--name-only", base, revision, "--", *paths],
        text=True,
    )
    return set(output.splitlines())


def verify_extension_source(revision: str) -> None:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if head != revision:
        raise ValueError("Requested extension revision differs from checkout HEAD")
    status = subprocess.check_output(
        [
            "git",
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            "scripts/df",
            "scripts/data",
            "scripts/encoders",
            "scripts/ranking",
            "scripts/planning",
        ],
        text=True,
    )
    if status.strip():
        raise ValueError("Modified or untracked code violates reviewed extension")

    training_changes = _changed_paths(
        PARENT_TRAINING_REVISION,
        revision,
        ["scripts/df", "scripts/data", "scripts/encoders"],
    )
    if any(not path.startswith("scripts/df/extension/") for path in training_changes):
        raise ValueError("Existing DF/data/encoder source changed for the extension")
    ranking_changes = _changed_paths(RANKING_REVISION, revision, ["scripts/ranking"])
    if any(path != "scripts/ranking/extension_evaluate.py" for path in ranking_changes):
        raise ValueError("Existing ranking source changed for the extension")
    if _changed_paths(RANKING_REVISION, revision, ["scripts/planning"]):
        raise ValueError("Existing planning helpers changed for the extension")


def validate_split_compatible_dataset_identity(
    training_identity: dict, evaluation_identity: dict
) -> None:
    """Bind validation windows to the training normalizer without equating splits."""
    if (
        not isinstance(training_identity, dict)
        or not isinstance(evaluation_identity, dict)
        or training_identity.get("split") != "train"
        or evaluation_identity.get("split") != "validation"
    ):
        raise ValueError("Expected training-split and validation-split identities")

    training_normalizer = training_identity.get("normalizer_digest")
    evaluation_normalizer = evaluation_identity.get("normalizer_digest")
    if (
        not isinstance(training_normalizer, str)
        or not training_normalizer
        or not isinstance(evaluation_normalizer, str)
        or not evaluation_normalizer
    ):
        raise ValueError("Training and validation normalizer digests are required")
    if training_normalizer != evaluation_normalizer:
        raise ValueError("Training and validation normalizer digests differ")


def validate_extension_authorization(
    path: Path,
    *,
    revision: str,
    config: ExtensionConfig,
    assets_sha256: str,
    run_id: str,
    parent_checkpoint_sha256: str,
) -> dict:
    record = json.loads(path.read_text())
    parent_hashes = record.get("parent_checkpoint_sha256", {})
    if (
        record.get("version") != 1
        or record.get("permission") != "df-extension-001"
        or record.get("code_revision") != revision
        or record.get("base_training_revision") != PARENT_TRAINING_REVISION
        or record.get("assets_index_sha256") != assets_sha256
        or record.get("parent_updates") != 50_000
        or record.get("target_updates") != 200_000
        or record.get("run_ids") != list(RUN_IDS)
        or record.get("recipe_digest") != config.digest()
        or parent_hashes.get(run_id) != parent_checkpoint_sha256
    ):
        raise ValueError("DF-EXT-001 authorization does not match this run")
    return record


def validate_parent_report(
    parent_dir: Path, run_record: dict, checkpoint_sha256: str
) -> dict:
    """Require the original 50k checkpoint and completed report to agree."""
    ledger = json.loads((parent_dir / "run_state.json").read_text())
    record = json.loads((parent_dir / "run_record.json").read_text())
    report = json.loads((parent_dir / "training_report.json").read_text())
    expected = record["identity"]
    checkpoint_path = parent_dir / "step-050000.pt"
    if (
        expected != ledger.get("identity")
        or expected != run_record
        or report.get("status") != "completed"
        or report.get("run_id") != expected["run"]["run_id"]
        or report.get("code_revision") != PARENT_TRAINING_REVISION
        or report.get("config_hash") != expected["recipe"]
        or report.get("gpu_uuid") != expected["run"]["gpu_uuid"]
        or report.get("checkpoint_sha256") != checkpoint_sha256
        or Path(report.get("checkpoint", "")).resolve() != checkpoint_path.resolve()
        or report.get("completed_updates") != 50_000
        or report.get("attempted_updates") != 50_000
        or ledger.get("completed_updates") != 50_000
        or ledger.get("attempted_updates") != 50_000
        or ledger.get("last_checkpoint_name") != checkpoint_path.name
        or ledger.get("last_checkpoint_sha256") != checkpoint_sha256
        or report.get("model_seconds") != ledger.get("model_seconds")
        or report.get("work_attempts") != ledger.get("work_attempts")
        or not (parent_dir / "metrics.jsonl").is_file()
    ):
        raise ValueError("Original final report/checkpoint/ledger mismatch")
    return {"ledger": ledger, "record": record, "report": report}
