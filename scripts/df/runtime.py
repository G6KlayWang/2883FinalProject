"""Shared fixed numerical/resource controls and the32-update readiness envelope."""

from contextlib import contextmanager
import fcntl
import json
import os
import subprocess
import random
import numpy as np
import torch
from pathlib import Path
from types import SimpleNamespace
from collections.abc import Iterator
from scripts.df.config import DFConfig
from scripts.data.file_io import sha256_file
from scripts.encoders.config import RuntimeConfig
from scripts.encoders.runtime import configure_process
from scripts.encoders.devices import GpuLeases, verify_idle_gpus

SMOKE_CAPS = {"A-seed0": 16, "B-seed0": 8, "C-seed0": 8}
RUN_IDS = tuple(f"{arm}-seed{seed}" for seed in (0, 1) for arm in ("A", "B", "C"))


def controls(config: DFConfig) -> RuntimeConfig:
    return RuntimeConfig(
        workers=0,
        prefetch=2,
        intraop_threads=2,
        interop_threads=1,
        max_seconds=config.max_seconds,
        max_frames=None,
        checkpoint_every=config.checkpoint_every,
        gradient_terms_every=1,
        keep_checkpoints=config.keep_checkpoints,
        disk_reserve_gib=40.0,
        memory_limit_gib=200.0,
    )


def configure(config: DFConfig) -> None:
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.set_default_dtype(torch.float32)
    configure_process(
        SimpleNamespace(runtime=controls(config), tf32_matmul=False, tf32_cudnn=False)
    )


@contextmanager
def gpu_ownership(uuid: str, inherited_fd: int | None = None) -> Iterator[None]:
    directory = Path("/tmp/pusht-encoder-gpu-locks")
    if inherited_fd is not None:
        stat = os.fstat(inherited_fd)
        expected = (directory / (uuid + ".lock")).stat()
        if (stat.st_dev, stat.st_ino) != (expected.st_dev, expected.st_ino):
            raise ValueError(
                "Inherited GPU lease does not match requested physical UUID"
            )
        fcntl.flock(inherited_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    else:
        with GpuLeases(directory, [uuid]):
            verify_idle_gpus([uuid])
            yield


def validate_authorization(path: Path, *, revision: str, recipe_digest: str) -> dict:
    record = json.loads(path.read_text())
    if (
        record.get("permission") != "full-df-training"
        or record.get("code_revision") != revision
        or record.get("recipe_digest") != recipe_digest
        or record.get("run_ids") != list(RUN_IDS)
    ):
        raise ValueError(
            "Production requires a separate exact six-run user authorization receipt"
        )
    return record


def charge_smoke(index_path: Path, run_id: str) -> None:
    path = index_path.parent / "readiness-smoke-budget.json"
    # Lock file descriptor is held during the small receipt mutation.
    with (path.parent / (path.name + ".lock")).open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        value = (
            json.loads(path.read_text())
            if path.exists()
            else {"asset_index_sha256": sha256_file(index_path), "attempts": {}}
        )
        if value["asset_index_sha256"] != sha256_file(index_path):
            raise ValueError("Smoke budget belongs to different assets")
        count = value["attempts"].get(run_id, 0)
        if (
            run_id not in SMOKE_CAPS
            or count >= SMOKE_CAPS[run_id]
            or sum(value["attempts"].values()) >= 32
        ):
            raise ValueError(
                "Readiness smoke optimizer-attempt budget exhausted; preserve and report"
            )
        value["attempts"][run_id] = count + 1
        from scripts.encoders.checkpoints import replace_json

        replace_json(path, value)


def verify_source(revision: str) -> None:
    if (
        subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        != revision
    ):
        raise ValueError("DF requested revision differs from checkout HEAD")
    subprocess.run(
        [
            "git",
            "diff",
            "--exit-code",
            "HEAD",
            "--",
            "scripts/df",
            "scripts/data",
            "scripts/encoders",
        ],
        check=True,
    )
    extra = subprocess.check_output(
        [
            "git",
            "ls-files",
            "--others",
            "--exclude-standard",
            "--",
            "scripts/df",
            "scripts/data",
            "scripts/encoders",
        ],
        text=True,
    )
    if extra.strip():
        raise ValueError("Untracked source violates exact reviewed DF checkout")
