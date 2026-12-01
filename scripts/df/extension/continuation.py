"""Continue a copied DF checkpoint without altering the original run."""

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path

import torch

from scripts.data.file_io import sha256_file, write_json_new
from scripts.df.config import DFConfig
from scripts.df.training import DFTrainer
from scripts.encoders.artifacts import identity_digest
from scripts.encoders.checkpoints import (
    capture_rng,
    load_checkpoint,
    replace_json,
    restore_rng,
    save_checkpoint,
)


PARENT_UPDATES = 50_000
TARGET_UPDATES = 200_000
EVALUATION_UPDATES = (100_000, 150_000, 200_000)
INDEX_NAME = "extension_checkpoints.json"


@dataclass(frozen=True)
class ExtensionConfig:
    """Readiness recipe with only the total update target extended."""

    parent: DFConfig
    max_updates: int = TARGET_UPDATES

    def validate(self) -> None:
        self.parent.validate()
        if (
            type(self.max_updates) is not int
            or self.max_updates <= self.parent.max_updates
        ):
            raise ValueError("Extension target must exceed the parent update target")

    def to_dict(self) -> dict:
        value = self.parent.to_dict()
        value["max_updates"] = self.max_updates
        return value

    def digest(self) -> str:
        return identity_digest(self.to_dict())

    def __getattr__(self, name: str):
        return getattr(self.parent, name)


class ContinuationTrainer(DFTrainer):
    """Use the existing DF update path with protected extension milestones."""

    def __init__(
        self,
        config: ExtensionConfig,
        dataset,
        output: Path,
        identity: dict,
        *,
        device: str,
        parent_checkpoint: Path | None = None,
        parent_identity: dict | None = None,
        expected_parent_updates: int | None = None,
        parent_state: dict | None = None,
        extension_record: dict | None = None,
        resume: Path | None = None,
        parent_checkpoint_sha256: str | None = None,
    ):
        if (parent_checkpoint is None) == (resume is None):
            raise ValueError("Specify exactly one parent checkpoint or child resume")
        self._skip_initial_checkpoint = parent_checkpoint is not None
        super().__init__(
            config,
            dataset,
            output,
            identity,
            device=device,
            resume=resume,
        )
        self._skip_initial_checkpoint = False
        self.checkpoint_index = self.output / INDEX_NAME

        if parent_checkpoint is not None:
            if parent_identity is None or expected_parent_updates is None:
                raise ValueError("Parent identity and update count are required")
            if extension_record is not None:
                write_extension_record(self.output, extension_record)
            if parent_state is None:
                parent_sha256 = parent_checkpoint_sha256 or sha256_file(
                    parent_checkpoint
                )
                state = load_checkpoint(parent_checkpoint)
            else:
                if parent_checkpoint_sha256 is None:
                    raise ValueError("Verified parent state requires its exact hash")
                state = parent_state
                parent_sha256 = parent_checkpoint_sha256
            self._restore_parent(
                parent_checkpoint,
                state,
                parent_identity,
                expected_parent_updates,
                parent_sha256,
            )
            self._write_checkpoint_index({})
            self._checkpoint()
        else:
            if not self.checkpoint_index.is_file():
                raise ValueError("Extension resume is missing its checkpoint index")
            index = json.loads(self.checkpoint_index.read_text())
            if (
                index.get("identity") != self.identity
                or index.get("config_digest") != config.digest()
            ):
                raise ValueError("Extension checkpoint index identity mismatch")
            self._register_checkpoint(self.last_checkpoint)

    def _restore_parent(
        self,
        checkpoint: Path,
        state: dict,
        parent_identity: dict,
        expected_updates: int,
        parent_sha256: str,
    ) -> None:
        ledger_path = checkpoint.parent / "run_state.json"
        record_path = checkpoint.parent / "run_record.json"
        history_path = checkpoint.parent / "metrics.jsonl"
        ledger = json.loads(ledger_path.read_text())
        record = json.loads(record_path.read_text())
        parent_run = {
            "recipe": self.config.parent.digest(),
            "dataset": self.dataset.identity,
            "run": parent_identity,
        }
        if (
            checkpoint.name != f"step-{expected_updates:06d}.pt"
            or state.get("kind") != "diffusion-forcing"
            or state.get("checkpoint_role") not in ("intermediate", "final")
            or state.get("identity") != parent_run
            or ledger.get("identity") != parent_run
            or record.get("identity") != parent_run
            or record.get("config") != self.config.parent.to_dict()
            or state.get("config") != self.config.parent.to_dict()
            or any(
                source.get(field) != expected_updates
                for source in (state, ledger)
                for field in ("completed_updates", "attempted_updates")
            )
            or state.get("sampler_next_update") != expected_updates
            or state.get("scheduler_next_update") != expected_updates
            or ledger.get("last_checkpoint_name") != checkpoint.name
            or ledger.get("last_checkpoint_sha256") != parent_sha256
            or ledger.get("work_attempts") != state.get("work_attempts")
            or ledger.get("model_seconds") != state.get("model_seconds")
            or not isinstance(state.get("optimizer"), dict)
            or set(state.get("generators", {})) != {"levels", "noise"}
            or not isinstance(state.get("global_rng"), dict)
            or not history_path.is_file()
        ):
            raise ValueError("Parent checkpoint/ledger/history identity mismatch")

        parent_history = history_path.read_bytes()
        rows = parent_history.splitlines()
        if len(rows) != expected_updates:
            raise ValueError("Parent metric history does not cover its checkpoint")
        previous_seconds = -1.0
        for update, line in enumerate(rows, start=1):
            row = json.loads(line)
            seconds = row.get("model_seconds")
            if (
                row.get("update") != update
                or not isinstance(seconds, (int, float))
                or not math.isfinite(seconds)
                or any(
                    not isinstance(row.get(key), (int, float))
                    or not math.isfinite(row[key])
                    for key in ("action", "feature", "total")
                )
                or seconds < previous_seconds
            ):
                raise ValueError("Parent metric history is invalid or noncontiguous")
            previous_seconds = seconds
        if previous_seconds != state["model_seconds"]:
            raise ValueError("Parent final metric time differs from checkpoint")

        child_history = self.output / "metrics.jsonl"
        with child_history.open("xb") as destination:
            destination.write(parent_history)
            destination.flush()
            os.fsync(destination.fileno())

        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        for name, generator in self.generators.items():
            generator.set_state(state["generators"][name].cpu())
        self.completed_updates = expected_updates
        self.attempted_updates = expected_updates
        self.work_attempts = state["work_attempts"]
        self.model_seconds = state["model_seconds"]
        self.last_checkpoint = None
        self.last_checkpoint_sha256 = None
        self.resume_sha256 = parent_sha256
        restore_rng(state["global_rng"], self.device)

    def _write_checkpoint_index(self, checkpoints: dict) -> None:
        replace_json(
            self.checkpoint_index,
            {
                "version": 1,
                "identity": self.identity,
                "config_digest": self.config.digest(),
                "checkpoints": checkpoints,
            },
        )

    def _register_checkpoint(self, path: Path | None) -> None:
        if path is None:
            return
        update = self.completed_updates
        if update not in (PARENT_UPDATES, *EVALUATION_UPDATES):
            return
        digest = (
            self.last_checkpoint_sha256
            if path == self.last_checkpoint
            else sha256_file(path)
        )
        index = json.loads(self.checkpoint_index.read_text())
        entry = {"path": path.name, "sha256": digest, "completed_updates": update}
        existing = index["checkpoints"].get(str(update))
        if existing is not None and existing != entry:
            raise ValueError("Protected extension checkpoint hash changed")
        index["checkpoints"][str(update)] = entry
        self._write_checkpoint_index(index["checkpoints"])

    def _checkpoint(self) -> Path | None:
        if getattr(self, "_skip_initial_checkpoint", False):
            return None
        path = self.output / f"step-{self.completed_updates:06d}.pt"
        if path == self.last_checkpoint:
            self._register_checkpoint(path)
            return path
        save_checkpoint(
            path,
            {
                "checkpoint_version": 1,
                "kind": "diffusion-forcing",
                "identity": self.identity,
                "checkpoint_role": (
                    "final"
                    if self.completed_updates == self.config.max_updates
                    else "intermediate"
                ),
                "config": self.config.to_dict(),
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "generators": {
                    name: generator.get_state()
                    for name, generator in self.generators.items()
                },
                "global_rng": capture_rng(self.device),
                "completed_updates": self.completed_updates,
                "attempted_updates": self.attempted_updates,
                "work_attempts": self.work_attempts,
                "model_seconds": self.model_seconds,
                "sampler_next_update": self.completed_updates,
                "scheduler_next_update": self.completed_updates,
            },
        )
        self.last_checkpoint = path
        self.last_checkpoint_sha256 = sha256_file(path)
        self._ledger()
        self._register_checkpoint(path)
        self._prune_checkpoints()
        return path

    def _prune_checkpoints(self) -> None:
        paths = sorted(
            self.output.glob("step-*.pt"), key=lambda path: int(path.stem[5:])
        )
        keep = {path for path in paths[-self.config.keep_checkpoints :]}
        index = json.loads(self.checkpoint_index.read_text())
        keep.update(
            self.output / entry["path"] for entry in index["checkpoints"].values()
        )
        for path in paths:
            if path not in keep:
                path.unlink()


def parent_directory_manifest(directory: Path) -> tuple[list[dict], str]:
    """Hash every regular file without following links or changing the parent."""
    files = []
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(
                "Parent run contains a symlink; cannot attest immutability"
            )
        if path.is_file():
            files.append(
                {
                    "path": path.relative_to(directory).as_posix(),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    if not files:
        raise ValueError("Parent run directory is empty")
    return files, identity_digest(files)


def write_extension_record(path: Path, payload: dict) -> None:
    write_json_new(path / "extension_record.json", payload)


def validate_extension_checkpoint(
    checkpoint: Path,
    *,
    run_id: str,
    code_revision: str,
    assets_sha256: str,
    config: ExtensionConfig,
) -> tuple[dict, dict]:
    """Bind a retained checkpoint to the completed child run and its parent."""
    checkpoint = checkpoint.resolve()
    run_dir = checkpoint.parent
    try:
        update = int(checkpoint.stem.removeprefix("step-"))
    except ValueError as error:
        raise ValueError("Extension checkpoint filename has no update count") from error
    if (
        checkpoint.name != f"step-{update:06d}.pt"
        or update not in EVALUATION_UPDATES
        or run_dir.name != run_id
    ):
        raise ValueError("Only the declared extension checkpoint is evaluable")

    record = json.loads((run_dir / "extension_record.json").read_text())
    report = json.loads((run_dir / "extension_report.json").read_text())
    ledger = json.loads((run_dir / "run_state.json").read_text())
    run_record = json.loads((run_dir / "run_record.json").read_text())
    index_path = run_dir / INDEX_NAME
    index = json.loads(index_path.read_text())
    integrity = json.loads((run_dir / "parent_integrity.json").read_text())
    digest = sha256_file(checkpoint)
    entry = index.get("checkpoints", {}).get(str(update))
    expected_identity = run_record.get("identity")
    if (
        record.get("code_revision") != code_revision
        or record.get("run_id") != run_id
        or record.get("assets_index_sha256") != assets_sha256
        or record.get("extension_config_digest") != config.digest()
        or index.get("identity") != expected_identity
        or index.get("config_digest") != config.digest()
        or entry
        != {"path": checkpoint.name, "sha256": digest, "completed_updates": update}
        or report.get("status") != "completed"
        or report.get("run_id") != run_id
        or report.get("code_revision") != code_revision
        or report.get("config_digest") != config.digest()
        or report.get("completed_updates") != TARGET_UPDATES
        or report.get("parent_unchanged") is not True
        or report.get("extension_checkpoint_index_sha256") != sha256_file(index_path)
        or report.get("checkpoint_sha256")
        != index["checkpoints"][str(TARGET_UPDATES)]["sha256"]
        or ledger.get("identity") != expected_identity
        or run_record.get("config") != config.to_dict()
        or ledger.get("completed_updates") != TARGET_UPDATES
        or ledger.get("attempted_updates") != TARGET_UPDATES
        or ledger.get("last_checkpoint_name") != f"step-{TARGET_UPDATES:06d}.pt"
        or ledger.get("last_checkpoint_sha256")
        != index["checkpoints"][str(TARGET_UPDATES)]["sha256"]
        or not integrity.get("unchanged")
        or integrity.get("parent_directory_sha256_before")
        != integrity.get("parent_directory_sha256_after")
        or integrity.get("parent_checkpoint_sha256_before")
        != integrity.get("parent_checkpoint_sha256_after")
        or integrity.get("parent_checkpoint_sha256_before")
        != record.get("parent_checkpoint_sha256")
    ):
        raise ValueError("Extension checkpoint/run/parent provenance mismatch")

    state = load_checkpoint(checkpoint)
    identity = state.get("identity", {})
    if (
        identity != expected_identity
        or identity.get("recipe") != config.digest()
        or identity.get("run", {}).get("code_revision") != code_revision
        or identity.get("run", {}).get("run_id") != run_id
        or identity.get("run", {}).get("assets_index_sha256") != assets_sha256
        or state.get("config") != config.to_dict()
        or state.get("completed_updates") != update
        or state.get("attempted_updates") != update
        or state.get("sampler_next_update") != update
        or state.get("scheduler_next_update") != update
        or state.get("checkpoint_role")
        != ("final" if update == TARGET_UPDATES else "intermediate")
    ):
        raise ValueError("Extension checkpoint state/recipe/update identity mismatch")
    return state, {
        "checkpoint_sha256": digest,
        "parent_checkpoint_sha256": record["parent_checkpoint_sha256"],
        "extension_record_sha256": sha256_file(run_dir / "extension_record.json"),
        "extension_checkpoint_index_sha256": sha256_file(index_path),
        "ledger_sha256": sha256_file(run_dir / "run_state.json"),
        "update": update,
    }
