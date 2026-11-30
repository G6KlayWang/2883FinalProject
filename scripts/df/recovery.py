"""Explicit checkpoint-tail rollback with an interrupt-safe, bounded rollforward."""

import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
from scripts.data.file_io import sha256_file, write_json_new
from scripts.encoders.checkpoints import replace_json


def replace_bytes(path: Path, payload: bytes) -> None:
    fd, name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".incomplete", dir=path.parent
    )
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def finish_pending(directory: Path, checkpoint: Path) -> dict:
    pending_path = directory / "recovery-pending.json"
    pending = json.loads(pending_path.read_text())
    archive = Path(pending["archive"])
    if archive.parent != directory or not archive.name.startswith("recovery-"):
        raise ValueError("Recovery archive path changed")
    receipt = json.loads((archive / "receipt.json").read_text())
    if (
        sha256_file(archive / "receipt.json") != pending["receipt_sha256"]
        or sha256_file(checkpoint) != receipt["checkpoint_sha256"]
        or sha256_file(archive / "run_state.json") != receipt["original_ledger_sha256"]
    ):
        raise ValueError("Pending recovery provenance changed")
    original = archive / "metrics.jsonl"
    if sha256_file(original) != receipt["original_history_sha256"]:
        raise ValueError("Archived recovery history changed")
    prefix = b"".join(
        original.read_bytes().splitlines(keepends=True)[: receipt["restored_updates"]]
    )
    history = directory / "metrics.jsonl"
    active_history = history.read_bytes() if history.exists() else b""
    if active_history not in (original.read_bytes(), prefix):
        raise ValueError(
            "Active recovery history is neither original nor committed prefix"
        )
    original_ledger = json.loads((archive / "run_state.json").read_text())
    expected_target = {
        **original_ledger,
        "completed_updates": receipt["restored_updates"],
        "attempted_updates": receipt["restored_updates"],
        "model_seconds": receipt["retained_model_seconds"],
        "recovery_receipt": str(archive / "receipt.json"),
    }
    if pending["target_ledger"] != expected_target:
        raise ValueError(
            "Pending recovery target differs from archived original provenance"
        )
    ledger = json.loads((directory / "run_state.json").read_text())
    if (
        ledger != pending["target_ledger"]
        and sha256_file(directory / "run_state.json")
        != receipt["original_ledger_sha256"]
    ):
        raise ValueError("Active recovery ledger changed unexpectedly")
    for name, digest in receipt["archived_files"].items():
        active, saved = directory / name, archive / name
        if active.exists():
            if sha256_file(active) != digest:
                raise ValueError("Orphan checkpoint/temporary artifact changed")
            active.rename(saved)
        elif not saved.exists() or sha256_file(saved) != digest:
            raise ValueError("Recovery orphan archive missing")
    replace_bytes(history, prefix)
    replace_json(directory / "run_state.json", pending["target_ledger"])
    marker = archive / "applied.json"
    if not marker.exists():
        write_json_new(
            marker,
            {"status": "APPLIED", "checkpoint_sha256": receipt["checkpoint_sha256"]},
        )
    pending_path.unlink()
    return pending["target_ledger"]


def recover_tail(directory: Path, ledger: dict, state: dict, checkpoint: Path) -> dict:
    """Never restart automatically. Preserve all original bytes and observed time."""
    if (directory / "recovery-pending.json").exists():
        return finish_pending(directory, checkpoint)
    count = state["completed_updates"]
    history = directory / "metrics.jsonl"
    raw = history.read_bytes() if history.exists() else b""
    lines = raw.splitlines(keepends=True)
    rows = []
    for expected, line in enumerate(lines, 1):
        row = json.loads(line)
        if row.get("update") != expected or any(
            not math.isfinite(row[k])
            for k in ("action", "feature", "total", "model_seconds")
        ):
            raise ValueError(
                "Nonfinite/noncontiguous history cannot be recovered automatically"
            )
        rows.append(row)
    if len(rows) < count:
        raise ValueError("Committed checkpoint is ahead of persisted history")
    completed, attempted = ledger["completed_updates"], ledger["attempted_updates"]
    if (
        completed < count
        or attempted not in (completed, completed + 1)
        or len(rows) not in (completed, completed + 1)
    ):
        raise ValueError("Ledger/history counts inconsistent; preserve for inspection")
    seconds = max(
        state["model_seconds"],
        ledger["model_seconds"],
        rows[-1]["model_seconds"] if rows else 0.0,
    )
    if not math.isfinite(seconds):
        raise ValueError("Invalid persisted model time")
    tail = max(completed, len(rows)) - count
    orphans = [
        path
        for path in directory.glob("step-*.pt")
        if int(path.stem.split("-")[-1]) > count
    ]
    incomplete = list(directory.glob("*.incomplete"))
    if not (tail or attempted != completed or orphans or incomplete):
        return {**ledger, "model_seconds": seconds}
    archive = directory / f"recovery-{time.time_ns()}"
    archive.mkdir()
    shutil.copy2(directory / "run_state.json", archive / "run_state.json")
    # An empty original is still archived as an exact byte artifact.
    with (archive / "metrics.jsonl").open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    receipt = {
        "kind": "explicit-resume-checkpoint-rollback",
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": sha256_file(checkpoint),
        "restored_updates": count,
        "discarded_completed_updates": tail,
        "unresolved_attempts": attempted - completed,
        "retained_model_seconds": seconds,
        "unobserved_crash_tail": "unknown",
        "archived_files": {
            path.name: sha256_file(path) for path in orphans + incomplete
        },
        "original_ledger_sha256": sha256_file(directory / "run_state.json"),
        "original_history_sha256": sha256_file(archive / "metrics.jsonl"),
    }
    write_json_new(archive / "receipt.json", receipt)
    target = {
        **ledger,
        "completed_updates": count,
        "attempted_updates": count,
        "model_seconds": seconds,
        "recovery_receipt": str(archive / "receipt.json"),
    }
    # Journal is durable before moving any orphan or replacing active history/ledger.
    write_json_new(
        directory / "recovery-pending.json",
        {
            "archive": str(archive),
            "receipt_sha256": sha256_file(archive / "receipt.json"),
            "target_ledger": target,
        },
    )
    return finish_pending(directory, checkpoint)
