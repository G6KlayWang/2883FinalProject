"""Resumable deterministic LEWM training over compact frozen-cache windows."""

from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

from scripts.data.file_io import sha256_file, write_json_new
from scripts.encoders.artifacts import identity_digest
from scripts.encoders.checkpoints import capture_rng, restore_rng, replace_json
from scripts.encoders.environment import environment_record
from scripts.df.runtime import gpu_ownership
from scripts.encoders.runtime import require_single_gpu
from scripts.lewm.config import (
    ACTION_NORMALIZER_DIGEST,
    EXPECTED_TRAIN_WINDOWS,
    EXPECTED_VALIDATION_WINDOWS,
    RECIPE,
    RUN_IDS,
    learning_rate_factor,
    recipe_digest,
    update_budget,
)
from scripts.lewm.data import pack_sequence_dataset, verify_packed_alignment
from scripts.lewm.model import Predictor

LOG_EVERY = 1000
CHECKPOINT_KIND = "lewm-frozen-feature-predictor"


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    *,
    identity: dict,
    completed_updates: int,
    epoch: int,
    batch_cursor: int,
    permutation: torch.Tensor,
    device: torch.device | None = None,
) -> str:
    """Atomically write model, optimizer, schedule, RNG and sampler continuation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = next(model.parameters()).device
    state = {
        "checkpoint_version": 1,
        "kind": CHECKPOINT_KIND,
        "identity": identity,
        "recipe": RECIPE,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "completed_updates": completed_updates,
        "epoch": epoch,
        "batch_cursor": batch_cursor,
        "permutation": permutation.detach().cpu().clone(),
        "rng": capture_rng(device),
    }
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".incomplete", dir=path.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        torch.save(state, temporary)
        with temporary.open("rb") as saved:
            os.fsync(saved.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return sha256_file(path)


def restore_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    *,
    expected_identity: dict,
    device: torch.device,
) -> dict:
    """Restore a trusted LEWM checkpoint only when its complete identity agrees."""
    state = torch.load(Path(path), map_location="cpu", weights_only=False)
    if (
        not isinstance(state, dict)
        or state.get("checkpoint_version") != 1
        or state.get("kind") != CHECKPOINT_KIND
        or state.get("identity") != expected_identity
        or state.get("recipe") != RECIPE
    ):
        raise ValueError("LEWM checkpoint/recipe/source identity mismatch")
    if (
        type(state.get("completed_updates")) is not int
        or type(state.get("epoch")) is not int
        or type(state.get("batch_cursor")) is not int
        or state["completed_updates"] < 0
        or state["epoch"] < 0
        or state["batch_cursor"] < 0
        or not torch.is_tensor(state.get("permutation"))
    ):
        raise ValueError("LEWM checkpoint continuation state is malformed")
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    if scheduler is None:
        if state.get("scheduler") is not None:
            raise ValueError("LEWM checkpoint has unexpected scheduler state")
    else:
        if not isinstance(state.get("scheduler"), dict):
            raise ValueError("LEWM checkpoint is missing scheduler state")
        scheduler.load_state_dict(state["scheduler"])
    restore_rng(state["rng"], device)
    return state


def epoch_permutation(size: int, epoch: int, seed: int = 0) -> torch.Tensor:
    if type(size) is not int or size <= 0 or type(epoch) is not int or epoch < 0:
        raise ValueError("Invalid LEWM permutation dimensions")
    generator = torch.Generator(device="cpu").manual_seed(seed + epoch * 1_000_003)
    return torch.randperm(size, generator=generator)


def _optimizer(model: torch.nn.Module):
    return torch.optim.AdamW(
        model.parameters(),
        lr=RECIPE["optimizer"]["learning_rate_peak"],
        betas=tuple(RECIPE["optimizer"]["betas"]),
        eps=RECIPE["optimizer"]["epsilon"],
        weight_decay=RECIPE["optimizer"]["weight_decay"],
        foreach=False,
    )


def _scheduler(optimizer, total_updates: int, warmup_updates: int):
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda index: learning_rate_factor(
            min(index, total_updates), total_updates, warmup_updates
        ),
    )


def _atomic_link(source: Path, destination: Path) -> None:
    if destination.exists():
        if sha256_file(source) != sha256_file(destination):
            raise FileExistsError(f"LEWM milestone already contains different bytes: {destination}")
        return
    os.link(source, destination)


def _append_json_line(stream, value: dict) -> None:
    stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")


def _write_run_state(path: Path, identity: dict, progress: dict) -> None:
    replace_json(path, {"identity": identity, **progress})


def _parameter_count(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def _optimizer_update(model, features, actions, targets, optimizer, scheduler, device):
    """Apply the shared production update path to one batch."""
    optimizer.zero_grad(set_to_none=True)
    enabled = device.type == "cuda"
    context = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if enabled
        else nullcontext()
    )
    with context:
        prediction = model(features, actions)
        loss = F.mse_loss(prediction.float(), targets.float())
    if not torch.isfinite(loss):
        raise FloatingPointError("LEWM nonfinite next-feature MSE")
    loss.backward()
    gradient_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        RECIPE["optimizer"]["gradient_clip_norm"],
        error_if_nonfinite=True,
    )
    if not torch.isfinite(gradient_norm):
        raise FloatingPointError("LEWM nonfinite gradient norm")
    learning_rate_used = optimizer.param_groups[0]["lr"]
    optimizer.step()
    scheduler.step()
    return loss.detach(), learning_rate_used


def _nested_exact_equal(left, right) -> bool:
    if torch.is_tensor(left) and torch.is_tensor(right):
        return torch.equal(left, right)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _nested_exact_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)) and isinstance(right, type(left)):
        return len(left) == len(right) and all(
            _nested_exact_equal(a, b) for a, b in zip(left, right)
        )
    return left == right


def _checkpoint_identity(
    *,
    run_id: str,
    code_revision: str,
    gpu_uuid: str,
    assets_sha256: str,
    run_record: dict,
    train_dataset,
    validation_dataset,
) -> dict:
    return {
        "run_id": run_id,
        "code_revision": code_revision,
        "upstream_revision": "8edfeb336732b5f3ce7b8b210d0ba370a09e2cac",
        "upstream_module_sha256": "0b258a9e8dc24c29fcb1e8c50a09ec78b8ea85aeb79e21dd8adf712396646620",
        "recipe_digest": recipe_digest(),
        "assets_index_sha256": assets_sha256,
        "gpu_uuid": gpu_uuid,
        "gpu_name": torch.cuda.get_device_name(0),
        "environment": environment_record(),
        "encoder_assets": run_record,
        "train_dataset_identity": train_dataset.identity,
        "validation_dataset_identity": validation_dataset.identity,
    }


def _run_epoch(
    *,
    model: torch.nn.Module,
    packed,
    optimizer,
    scheduler,
    device: torch.device,
    permutation: torch.Tensor,
    completed_updates: int,
    total_updates: int,
    warmup_updates: int,
    metrics,
    run_id: str,
) -> tuple[int, float, float]:
    model.train()
    batch_size = RECIPE["data"]["batch_size"]
    updates = len(packed) // batch_size
    update_count = 0
    sum_loss = torch.zeros((), dtype=torch.float32, device=device)
    logged_loss = torch.zeros((), dtype=torch.float32, device=device)
    logged_count = 0
    epoch_started = time.monotonic()

    for batch_index in range(updates):
        begin = batch_index * batch_size
        indices = permutation[begin : begin + batch_size]
        features, actions, targets = packed.batch(indices)
        if features.device != device:
            features = features.to(device, non_blocking=True)
            actions = actions.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
        loss, lr_used = _optimizer_update(
            model, features, actions, targets, optimizer, scheduler, device
        )
        completed_updates += 1
        update_count += 1
        sum_loss.add_(loss.detach())
        logged_loss.add_(loss.detach())
        logged_count += 1
        if completed_updates % LOG_EVERY == 0:
            value = float((logged_loss / logged_count).item())
            _append_json_line(
                metrics,
                {
                    "event": "progress",
                    "run_id": run_id,
                    "completed_updates": completed_updates,
                    "loss_mse": value,
                    "learning_rate_used": lr_used,
                },
            )
            metrics.flush()
            print(
                f"LEWM_PROGRESS run={run_id} updates={completed_updates}/{total_updates} "
                f"loss={value:.7g} lr={lr_used:.6g}",
                flush=True,
            )
            logged_loss.zero_()
            logged_count = 0

    if update_count != updates:
        raise RuntimeError("LEWM epoch did not consume its complete drop-last batch count")
    if completed_updates > total_updates:
        raise RuntimeError("LEWM training exceeded its fixed update budget")
    epoch_loss = float((sum_loss / update_count).item())
    return completed_updates, epoch_loss, time.monotonic() - epoch_started


def _run_smoke(
    *,
    run_id,
    packed,
    identity,
    output,
    device,
    gpu_uuid,
    assets_sha256,
    encoder_assets,
    train_dataset,
    validation_dataset,
    code_revision,
    total_updates,
    warmup_updates,
):
    """Run a bounded production-path check in a separate diagnostic directory."""
    if run_id != "A-seed0":
        raise ValueError("LEWM readiness smoke is restricted to A-seed0")
    output = Path(output).resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError("Fresh LEWM smoke output directory must not exist")
    output.mkdir(parents=True)
    checkpoint_path = output / "smoke-checkpoint.pt"
    model = Predictor().to(device)
    optimizer = _optimizer(model)
    scheduler = _scheduler(optimizer, total_updates, warmup_updates)
    model.train()
    permutation = epoch_permutation(len(packed), epoch=0, seed=RECIPE["seed"])
    smoke_updates = 1_000
    batch_size = RECIPE["data"]["batch_size"]
    if len(packed) < (smoke_updates + 1) * batch_size:
        raise ValueError("LEWM smoke needs at least 1,001 distinct first-epoch batches")

    started = time.monotonic()
    for batch_index in range(smoke_updates):
        indices = permutation[batch_index * batch_size : (batch_index + 1) * batch_size]
        features, actions, targets = packed.batch(indices)
        features, actions, targets = (
            tensor.to(device, non_blocking=True) for tensor in (features, actions, targets)
        )
        loss, _ = _optimizer_update(
            model, features, actions, targets, optimizer, scheduler, device
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("LEWM smoke produced a nonfinite loss")

    checkpoint_sha = save_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        scheduler,
        identity=identity,
        completed_updates=smoke_updates,
        epoch=0,
        batch_cursor=smoke_updates,
        permutation=permutation,
        device=device,
    )

    next_indices = permutation[smoke_updates * batch_size : (smoke_updates + 1) * batch_size]
    next_batch = tuple(tensor.to(device) for tensor in packed.batch(next_indices))
    model.train()
    _optimizer_update(model, *next_batch, optimizer, scheduler, device)
    expected_model = {key: value.detach().clone() for key, value in model.state_dict().items()}
    expected_optimizer = optimizer.state_dict()
    expected_scheduler = scheduler.state_dict()

    resumed_model = Predictor().to(device)
    resumed_optimizer = _optimizer(resumed_model)
    resumed_scheduler = _scheduler(resumed_optimizer, total_updates, warmup_updates)
    restored = restore_checkpoint(
        checkpoint_path,
        resumed_model,
        resumed_optimizer,
        resumed_scheduler,
        expected_identity=identity,
        device=device,
    )
    if restored["completed_updates"] != smoke_updates:
        raise ValueError("LEWM smoke checkpoint update count differs")
    resumed_model.train()
    _optimizer_update(
        resumed_model, *next_batch, resumed_optimizer, resumed_scheduler, device
    )
    if not _nested_exact_equal(resumed_model.state_dict(), expected_model):
        raise RuntimeError("LEWM smoke checkpoint reload did not continue exactly")
    if not _nested_exact_equal(resumed_optimizer.state_dict(), expected_optimizer):
        raise RuntimeError("LEWM smoke optimizer continuation differs after reload")
    if not _nested_exact_equal(resumed_scheduler.state_dict(), expected_scheduler):
        raise RuntimeError("LEWM smoke scheduler continuation differs after reload")

    resumed_model.eval()
    with torch.no_grad():
        prediction = resumed_model(*next_batch[:2])
    if prediction.shape != next_batch[2].shape or not torch.isfinite(prediction).all():
        raise RuntimeError("LEWM smoke eval-mode prediction is malformed or nonfinite")

    report = {
        "status": "smoke-completed",
        "run_id": run_id,
        "code_revision": code_revision,
        "upstream_revision": "8edfeb336732b5f3ce7b8b210d0ba370a09e2cac",
        "protocol_sha256": "3b2c80f79d24d8f02bbb0ecda385b165bd3be99c95440c7f93a916eaed47e499",
        "recipe_digest": recipe_digest(),
        "identity_sha256": identity["run_identity_sha256"],
        "assets_sha256": assets_sha256,
        "encoder_assets": encoder_assets,
        "train_dataset_identity": train_dataset.identity,
        "validation_dataset_identity": validation_dataset.identity,
        "production_update_budget": update_budget(len(train_dataset)),
        "smoke_training_updates": smoke_updates,
        "continuation_probe_updates": 1,
        "total_optimizer_updates": smoke_updates + 1,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_completed_updates": smoke_updates,
        "resume_continuation_exact": True,
        "prediction_shape": list(prediction.shape),
        "prediction_finite": True,
        "parameter_count": _parameter_count(resumed_model),
        "gpu_uuid": gpu_uuid,
        "gpu_name": torch.cuda.get_device_name(0),
        "environment": environment_record(),
        "precision": RECIPE["precision"],
        "elapsed_seconds": time.monotonic() - started,
        "production_run": False,
    }
    write_json_new(output / "smoke_report.json", report)
    return report


def train_predictor(
    *,
    run_id: str,
    train_dataset,
    validation_dataset,
    encoder_assets: dict,
    assets_sha256: str,
    output: Path,
    code_revision: str,
    gpu_uuid: str,
    resume: Path | None = None,
    ready_file: Path | None = None,
    smoke: bool = False,
) -> dict:
    if run_id not in RUN_IDS:
        raise ValueError(f"Unsupported LEWM run: {run_id}")
    if len(train_dataset) != EXPECTED_TRAIN_WINDOWS or len(validation_dataset) != EXPECTED_VALIDATION_WINDOWS:
        raise ValueError("LEWM train/validation window counts differ from the frozen split")
    if (
        train_dataset.split != "train"
        or validation_dataset.split != "validation"
        or train_dataset.identity["normalizer_digest"] != ACTION_NORMALIZER_DIGEST
        or train_dataset.identity["normalizer_digest"] != validation_dataset.identity["normalizer_digest"]
        or train_dataset.identity["transform_sha256"] != validation_dataset.identity["transform_sha256"]
        or train_dataset.identity["feature_manifest_sha256"] == validation_dataset.identity["feature_manifest_sha256"]
    ):
        raise ValueError("LEWM split, normalizer, transform or feature-cache identities disagree")

    budget = update_budget(len(train_dataset))
    recipe_hash = recipe_digest()
    packed_cpu = pack_sequence_dataset(train_dataset)
    boundary_indices = [0, len(train_dataset) - 1]
    nonempty_episodes = [
        position
        for position, (start, stop) in enumerate(
            zip(train_dataset.cumulative[:-1], train_dataset.cumulative[1:])
        )
        if stop > start
    ]
    for position in (nonempty_episodes[0], nonempty_episodes[-1]):
        boundary_indices.extend(
            [train_dataset.cumulative[position], train_dataset.cumulative[position + 1] - 1]
        )
    verify_packed_alignment(train_dataset, packed_cpu, sorted(set(boundary_indices)))
    output = Path(output).resolve()
    device = torch.device("cuda:0")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != gpu_uuid:
        raise ValueError("CUDA_VISIBLE_DEVICES must be the exact assigned GPU UUID")
    random.seed(RECIPE["seed"])
    np.random.seed(RECIPE["seed"])
    with gpu_ownership(gpu_uuid):
        require_single_gpu()
        torch.manual_seed(RECIPE["seed"])
        torch.cuda.manual_seed_all(RECIPE["seed"])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        identity = _checkpoint_identity(
            run_id=run_id,
            code_revision=code_revision,
            gpu_uuid=gpu_uuid,
            assets_sha256=assets_sha256,
            run_record=encoder_assets,
            train_dataset=train_dataset,
            validation_dataset=validation_dataset,
        )
        identity["run_identity_sha256"] = identity_digest(identity)
        packed = packed_cpu.to("cuda:0")
        if len(packed) != len(train_dataset):
            raise ValueError("LEWM compact window index count differs from dataset")
        if smoke:
            if resume is not None or ready_file is not None:
                raise ValueError("LEWM smoke cannot resume or emit a production ready file")
            return _run_smoke(
                run_id=run_id,
                packed=packed,
                identity=identity,
                output=output,
                device=torch.device("cuda:0"),
                gpu_uuid=gpu_uuid,
                assets_sha256=assets_sha256,
                encoder_assets=encoder_assets,
                train_dataset=train_dataset,
                validation_dataset=validation_dataset,
                code_revision=code_revision,
                total_updates=budget["total_updates"],
                warmup_updates=budget["warmup_updates"],
            )
        checkpoint_dir = output / "checkpoints"
        if resume is None:
            if output.exists() or output.is_symlink():
                raise FileExistsError("Fresh LEWM output directory must not exist")
            output.mkdir(parents=True)
            checkpoint_dir.mkdir()
        else:
            if not output.is_dir() or not checkpoint_dir.is_dir():
                raise FileNotFoundError("LEWM resume output/checkpoint directory does not exist")
        model = Predictor().to(device)
        optimizer = _optimizer(model)
        scheduler = _scheduler(optimizer, budget["total_updates"], budget["warmup_updates"])
        attempts = 1

        if resume is None:
            record = {
                "status": "running",
                "run_id": run_id,
                "identity": identity,
                "recipe": RECIPE,
                "recipe_digest": recipe_hash,
                "encoder_assets": encoder_assets,
                "train_dataset_identity": train_dataset.identity,
                "validation_dataset_identity": validation_dataset.identity,
                "update_budget": budget,
                "parameter_count": _parameter_count(model),
            }
            write_json_new(output / "run_record.json", record)
            with (output / "metrics.jsonl").open("x"):
                pass
            completed_updates = 0
            start_epoch = 0
            _ = save_checkpoint(
                checkpoint_dir / "latest.pt",
                model,
                optimizer,
                scheduler,
                identity=identity,
                completed_updates=0,
                epoch=0,
                batch_cursor=0,
                permutation=torch.empty(0, dtype=torch.long),
                device=device,
            )
            checkpoint_path = checkpoint_dir / "latest.pt"
            checkpoint_sha = sha256_file(checkpoint_path)
            run_state = {
                "status": "running",
                "completed_updates": 0,
                "epoch": 0,
                "attempts": attempts,
                "last_checkpoint_path": str(checkpoint_path),
                "last_checkpoint_sha256": checkpoint_sha,
                "model_seconds": 0.0,
            }
            _write_run_state(output / "run_state.json", identity, run_state)

        if resume is not None:
            latest = (checkpoint_dir / "latest.pt").resolve()
            requested = Path(resume).resolve()
            if requested != latest:
                raise ValueError("LEWM resume must use this run's latest epoch checkpoint")
            record_path = output / "run_record.json"
            state_path = output / "run_state.json"
            if not record_path.is_file() or not state_path.is_file():
                raise ValueError("LEWM resume requires the original run record and state")
            record = json.loads(record_path.read_text())
            run_state = json.loads(state_path.read_text())
            if record.get("identity") != identity or run_state.get("identity") != identity:
                raise ValueError("LEWM resume identity differs from original run")
            checkpoint_sha = sha256_file(requested)
            restored = restore_checkpoint(
                requested,
                model,
                optimizer,
                scheduler,
                expected_identity=identity,
                device=device,
            )
            completed_updates = restored["completed_updates"]
            start_epoch = restored["epoch"]
            if (
                start_epoch * budget["updates_per_epoch"] != completed_updates
                or restored["batch_cursor"] != 0
                or run_state.get("completed_updates", -1) > completed_updates
                or run_state.get("last_checkpoint_sha256") not in (checkpoint_sha, None)
            ):
                raise ValueError("LEWM resume checkpoint is not a consistent epoch boundary")
            if completed_updates >= budget["total_updates"]:
                raise ValueError("LEWM run is already at its final update")
            if run_state.get("completed_updates") != completed_updates:
                write_json_new(
                    output / f"resume-reconcile-{time.time_ns()}.json",
                    {
                        "old_run_state": run_state,
                        "checkpoint_sha256": checkpoint_sha,
                        "checkpoint_completed_updates": completed_updates,
                        "reason": "Atomic checkpoint committed before run-state ledger update",
                    },
                )
            attempts = int(run_state.get("attempts", 0)) + 1
            run_state.update(
                status="running",
                attempts=attempts,
                last_checkpoint_path=str(requested),
                last_checkpoint_sha256=checkpoint_sha,
            )
            _write_run_state(state_path, identity, run_state)

        if ready_file is not None:
            ready_file = Path(ready_file).resolve()
            ready_file.parent.mkdir(parents=True, exist_ok=True)
            write_json_new(
                ready_file,
                {
                    "status": "training-ready",
                    "run_id": run_id,
                    "code_revision": code_revision,
                    "recipe_digest": recipe_hash,
                    "assets_sha256": assets_sha256,
                    "identity_sha256": identity["run_identity_sha256"],
                    "gpu_uuid": gpu_uuid,
                    "completed_updates": completed_updates,
                    "checkpoint_path": str(output / "checkpoints/latest.pt"),
                    "checkpoint_sha256": run_state["last_checkpoint_sha256"],
                },
            )

        attempt_path = output / f"attempt-{attempts:03d}-started.json"
        write_json_new(
            attempt_path,
            {
                "run_id": run_id,
                "attempt": attempts,
                "identity_sha256": identity["run_identity_sha256"],
                "starting_updates": completed_updates,
                "started_at_unix": time.time(),
            },
        )
        started_at = time.monotonic()
        cumulative_seconds = float(run_state.get("model_seconds", 0.0))
        milestone_epochs = set(RECIPE["checkpoint"]["milestone_epochs"])
        try:
            with (output / "metrics.jsonl").open("a") as metrics:
                for epoch in range(start_epoch, RECIPE["schedule"]["epochs"]):
                    permutation = epoch_permutation(len(train_dataset), epoch, RECIPE["seed"])
                    completed_updates, epoch_loss, epoch_seconds = _run_epoch(
                        model=model,
                        packed=packed,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        device=device,
                        permutation=permutation,
                        completed_updates=completed_updates,
                        total_updates=budget["total_updates"],
                        warmup_updates=budget["warmup_updates"],
                        metrics=metrics,
                        run_id=run_id,
                    )
                    cumulative_seconds += epoch_seconds
                    completed_epoch = epoch + 1
                    metrics_row = {
                        "event": "epoch",
                        "run_id": run_id,
                        "epoch": completed_epoch,
                        "completed_updates": completed_updates,
                        "train_loss_mse": epoch_loss,
                        "epoch_seconds": epoch_seconds,
                        "model_seconds": cumulative_seconds,
                    }
                    _append_json_line(metrics, metrics_row)
                    metrics.flush()

                    checkpoint_path = output / "checkpoints/latest.pt"
                    checkpoint_sha = save_checkpoint(
                        checkpoint_path,
                        model,
                        optimizer,
                        scheduler,
                        identity=identity,
                        completed_updates=completed_updates,
                        epoch=completed_epoch,
                        batch_cursor=0,
                        permutation=torch.empty(0, dtype=torch.long),
                        device=device,
                    )
                    if completed_epoch in milestone_epochs:
                        _atomic_link(
                            checkpoint_path,
                            output / "checkpoints" / f"epoch-{completed_epoch:03d}.pt",
                        )
                    run_state = {
                        "status": "running",
                        "completed_updates": completed_updates,
                        "epoch": completed_epoch,
                        "attempts": attempts,
                        "last_checkpoint_path": str(checkpoint_path),
                        "last_checkpoint_sha256": checkpoint_sha,
                        "model_seconds": cumulative_seconds,
                    }
                    _write_run_state(output / "run_state.json", identity, run_state)
                    print(
                        f"LEWM_EPOCH run={run_id} epoch={completed_epoch}/100 "
                        f"updates={completed_updates}/{budget['total_updates']} "
                        f"loss={epoch_loss:.7g} seconds={epoch_seconds:.1f}",
                        flush=True,
                    )

            if completed_updates != budget["total_updates"]:
                raise RuntimeError("LEWM did not complete the fixed 100-epoch budget")
            final_path = output / "checkpoints/epoch-100.pt"
            final_sha = sha256_file(final_path)
            report = {
                "status": "completed",
                "run_id": run_id,
                "code_revision": code_revision,
                "upstream_revision": "8edfeb336732b5f3ce7b8b210d0ba370a09e2cac",
                "protocol_sha256": "3b2c80f79d24d8f02bbb0ecda385b165bd3be99c95440c7f93a916eaed47e499",
                "recipe_digest": recipe_hash,
                "identity_sha256": identity["run_identity_sha256"],
                "assets_sha256": assets_sha256,
                "encoder_assets": encoder_assets,
                "train_dataset_identity": train_dataset.identity,
                "validation_dataset_identity": validation_dataset.identity,
                "update_budget": budget,
                "completed_updates": completed_updates,
                "attempts": attempts,
                "model_seconds": cumulative_seconds,
                "checkpoint_role": "final",
                "checkpoint_path": str(final_path),
                "checkpoint_sha256": final_sha,
                "parameter_count": _parameter_count(model),
                "gpu_uuid": gpu_uuid,
                "gpu_name": torch.cuda.get_device_name(0),
                "environment": environment_record(),
                "precision": RECIPE["precision"],
                "schedule": RECIPE["schedule"],
                "width_adaptation": "native 128D; upstream attention inner width remains 16x64",
                "validation_used_for_checkpoint_selection": False,
                "completed_at_unix": time.time(),
            }
            write_json_new(output / "training_report.json", report)
            _write_run_state(
                output / "run_state.json",
                identity,
                {**run_state, "status": "completed"},
            )
            write_json_new(
                output / f"attempt-{attempts:03d}-finished.json",
                {
                    "run_id": run_id,
                    "attempt": attempts,
                    "status": "completed",
                    "completed_updates": completed_updates,
                    "model_seconds": cumulative_seconds,
                    "training_report_sha256": sha256_file(output / "training_report.json"),
                    "finished_at_unix": time.time(),
                },
            )
            return report
        except Exception as error:
            _write_run_state(
                output / "run_state.json",
                identity,
                {
                    **run_state,
                    "status": "failed",
                    "last_error": f"{type(error).__name__}: {error}",
                    "failed_at_unix": time.time(),
                },
            )
            write_json_new(
                output / f"attempt-{attempts:03d}-finished.json",
                {
                    "run_id": run_id,
                    "attempt": attempts,
                    "status": "failed",
                    "completed_updates": completed_updates,
                    "error": f"{type(error).__name__}: {error}",
                    "traceback": __import__("traceback").format_exc(),
                    "finished_at_unix": time.time(),
                },
            )
            raise
