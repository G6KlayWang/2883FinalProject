"""Deterministic cached DF updates and strict, explicit checkpoint resume."""

from pathlib import Path
import json
import math
import os
import time
from collections.abc import Callable
import numpy as np
import torch
from scripts.data.file_io import sha256_file, write_json_new
from scripts.encoders.checkpoints import (
    save_checkpoint,
    load_checkpoint,
    replace_json,
    capture_rng,
    restore_rng,
)
from scripts.encoders.frames import BatchOrder
from scripts.encoders.runtime import check_resources, model_time_limit
from scripts.df.config import DFConfig
from scripts.df.model import CausalTransformer
from scripts.df.diffusion import DiffusionSchedule, noise_batch
from scripts.df.data import model_tokens
from scripts.df.recovery import recover_tail


def learning_rate(update: int, config: DFConfig) -> float:
    return config.learning_rate * min(1.0, update / config.warmup_updates)


class DFTrainer:
    def __init__(
        self,
        config: DFConfig,
        dataset,
        output: Path,
        identity: dict,
        *,
        device: str,
        resume: Path | None = None,
        charge_attempt: Callable | None = None,
    ):
        config.validate()
        self.config, self.dataset, self.output, self.device = (
            config,
            dataset,
            Path(output),
            torch.device(device),
        )
        self.identity = {
            "recipe": config.digest(),
            "dataset": dataset.identity,
            "run": identity,
        }
        self.charge_attempt = charge_attempt
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            self.model = CausalTransformer(
                width=config.width,
                layers=config.layers,
                heads=config.heads,
                feedforward=config.feedforward,
            ).to(self.device)
        self.schedule = DiffusionSchedule(
            timesteps=config.timesteps, sampling_steps=config.sampling_steps
        ).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=config.weight_decay,
            foreach=False,
        )
        self.order = BatchOrder(len(dataset), config.batch_size, config.seed)
        self.generators = {
            name: torch.Generator().manual_seed(config.seed + offset)
            for name, offset in [("levels", 1701), ("noise", 2701)]
        }
        self.completed_updates = self.attempted_updates = self.work_attempts = 0
        self.model_seconds = 0.0
        self.last_checkpoint = None
        self.last_checkpoint_sha256 = None
        self.resume_sha256 = None
        if resume is None:
            if self.output.exists() and any(self.output.iterdir()):
                raise FileExistsError(
                    "Fresh DF output must be empty; explicit resume required"
                )
            self.output.mkdir(parents=True, exist_ok=True)
            write_json_new(
                self.output / "run_record.json",
                {"identity": self.identity, "config": config.to_dict()},
            )
            self._ledger()
            self._checkpoint()  # Commit exact initialization before startup diagnostics.
        else:
            self._restore(Path(resume))

    def _ledger(self) -> None:
        replace_json(
            self.output / "run_state.json",
            {
                "identity": self.identity,
                "completed_updates": self.completed_updates,
                "attempted_updates": self.attempted_updates,
                "work_attempts": self.work_attempts,
                "model_seconds": self.model_seconds,
                "last_checkpoint_name": (
                    self.last_checkpoint.name if self.last_checkpoint else None
                ),
                "last_checkpoint_sha256": self.last_checkpoint_sha256,
            },
        )

    def _restore(self, path: Path) -> None:
        if (self.output / "nonfinite-failure.json").exists():
            raise ValueError(
                "Nonfinite DF failure is preserved; no automatic rollback fallback"
            )
        ledger = json.loads((self.output / "run_state.json").read_text())
        digest = sha256_file(path)
        if (
            ledger["last_checkpoint_name"] != path.name
            or ledger["last_checkpoint_sha256"] != digest
        ):
            raise ValueError("Stale DF checkpoint/hash mismatch")
        state = load_checkpoint(path)
        if (
            state.get("kind") != "diffusion-forcing"
            or state["identity"] != self.identity
            or ledger["identity"] != self.identity
            or json.loads((self.output / "run_record.json").read_text())["identity"]
            != self.identity
        ):
            raise ValueError("DF checkpoint/recipe/source identity mismatch")
        count = state["completed_updates"]
        if (
            state["attempted_updates"] != count
            or state["sampler_next_update"] != count
            or state["scheduler_next_update"] != count
        ):
            raise ValueError("DF checkpoint update cursors differ")
        ledger = recover_tail(self.output, ledger, state, path)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        for name, generator in self.generators.items():
            generator.set_state(state["generators"][name].cpu())
        restore_rng(state["global_rng"], self.device)
        self.completed_updates = self.attempted_updates = count
        self.work_attempts = max(state["work_attempts"], ledger["work_attempts"])
        self.model_seconds = max(state["model_seconds"], ledger["model_seconds"])
        self.last_checkpoint = path
        self.last_checkpoint_sha256 = digest
        # Never re-hash this input after retention may remove it.
        self.resume_sha256 = digest

    def _checkpoint(self) -> Path:
        path = self.output / f"step-{self.completed_updates:06d}.pt"
        if path == self.last_checkpoint:
            return path
        save_checkpoint(
            path,
            {
                "checkpoint_version": 1,
                "kind": "diffusion-forcing",
                "identity": self.identity,
                "checkpoint_role": (
                    "diagnostic"
                    if self.identity["run"].get("diagnostic")
                    else (
                        "final"
                        if self.completed_updates == self.config.max_updates
                        else "intermediate"
                    )
                ),
                "config": self.config.to_dict(),
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "generators": {
                    name: g.get_state() for name, g in self.generators.items()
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
        for old in sorted(self.output.glob("step-*.pt"))[
            : -self.config.keep_checkpoints
        ]:
            old.unlink()
        return path

    def nonfinite_failure(self, reason: str) -> None:
        write_json_new(
            self.output / "nonfinite-failure.json",
            {
                "reason": reason,
                "attempted_updates": self.attempted_updates,
                "completed_updates": self.completed_updates,
            },
        )
        raise FloatingPointError(reason)

    def diagnostic_loss(self, dataset, indices: list[int]) -> dict:
        # Independent fixed streams, no access to advancing training generators/order.
        clean = self.batch(dataset, indices)
        levels = torch.Generator().manual_seed(self.config.validation_seed)
        noise = torch.Generator().manual_seed(self.config.validation_seed + 1)
        mode = self.model.training
        try:
            self.model.eval()
            with torch.no_grad():
                noised, k = noise_batch(clean, self.schedule, levels, noise)
                terms = self.schedule.loss(self.model(noised, k), clean, k)
            return {name: value.item() for name, value in terms.items()}
        finally:
            self.model.train(mode)

    def batch(self, dataset, indices: list[int]) -> torch.Tensor:
        return torch.from_numpy(
            np.stack([model_tokens(dataset[index]) for index in indices])
        ).to(self.device)

    def run(
        self,
        *,
        stop_at: int,
        observer: Callable | None = None,
        should_stop: Callable | None = None,
        validation_dataset=None,
        resource_guard: Callable | None = None,
    ) -> Path:
        if (
            type(stop_at) is not int
            or not self.completed_updates <= stop_at <= self.config.max_updates
        ):
            raise ValueError("Explicit stop-at outside remaining DF budget")
        self.model.train()
        with model_time_limit(self.config.max_seconds - self.model_seconds):
            while self.completed_updates < stop_at:
                if should_stop and should_stop():
                    break
                if resource_guard:
                    try:
                        resource_guard()
                    except (MemoryError, OSError):
                        self._checkpoint()
                        raise
                started = time.monotonic()
                indices = self.order.indices(self.completed_updates)
                clean = self.batch(self.dataset, indices)
                self.attempted_updates = self.completed_updates + 1
                if self.charge_attempt:
                    self.charge_attempt()
                self.work_attempts += 1
                self._ledger()
                lr = learning_rate(self.attempted_updates, self.config)
                for group in self.optimizer.param_groups:
                    group["lr"] = lr
                self.optimizer.zero_grad(set_to_none=True)
                noised, levels = noise_batch(
                    clean,
                    self.schedule,
                    self.generators["levels"],
                    self.generators["noise"],
                )
                terms = self.schedule.loss(self.model(noised, levels), clean, levels)
                if not torch.isfinite(terms["total"]):
                    self.nonfinite_failure("Nonfinite DF loss")
                terms["total"].backward()
                if any(
                    not torch.isfinite(p.grad).all()
                    for p in self.model.parameters()
                    if p.grad is not None
                ):
                    self.nonfinite_failure("Nonfinite DF gradient")
                self.optimizer.step()
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                self.completed_updates = self.attempted_updates
                self.model_seconds += time.monotonic() - started
                row = {
                    "update": self.completed_updates,
                    **{name: value.item() for name, value in terms.items()},
                    "lr": lr,
                    "model_seconds": self.model_seconds,
                    "update_seconds": time.monotonic() - started,
                }
                if (
                    validation_dataset is not None
                    and self.config.validation_every
                    and self.completed_updates % self.config.validation_every == 0
                ):
                    diagnostic_start = time.monotonic()
                    row["validation_diagnostic"] = self.diagnostic_loss(
                        validation_dataset,
                        list(
                            range(
                                min(
                                    self.config.validation_windows,
                                    len(validation_dataset),
                                )
                            )
                        ),
                    )
                    self.model_seconds += time.monotonic() - diagnostic_start
                    row["model_seconds"] = self.model_seconds
                with (self.output / "metrics.jsonl").open("a") as handle:
                    handle.write(json.dumps(row, allow_nan=False) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                self._ledger()
                if self.completed_updates % self.config.checkpoint_every == 0:
                    self._checkpoint()
                if observer:
                    observer(row)
        return self._checkpoint()
