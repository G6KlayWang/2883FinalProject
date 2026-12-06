"""Portable frozen-feature training with full optimizer/random-state continuation."""

import argparse
import json
from pathlib import Path
import math
import time
import numpy as np
import torch
from scripts.common import (
    configure,
    device_name,
    dataset,
    rng_state,
    restore_rng,
    save_checkpoint,
)
from scripts.data.file_io import read_json, write_json_new
from scripts.df.config import DFConfig
from scripts.df.data import model_tokens
from scripts.df.diffusion import DiffusionSchedule, noise_batch
from scripts.df.model import CausalTransformer
from scripts.encoders.frames import BatchOrder
from scripts.lewm.model import Predictor
from scripts.lewm.data import pack_sequence_dataset
from scripts.lewm.config import learning_rate_factor


def train(kind):
    parser = argparse.ArgumentParser(
        description=f"Train frozen-feature {kind} with readable configuration"
    )
    parser.add_argument("--data-config", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--transform", type=Path)
    parser.add_argument("--config", type=Path, default=Path(f"configs/{kind}.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--steps",
        type=int,
        help="Bounded stop, without changing the configured schedule",
    )
    parser.add_argument(
        "--updates",
        type=int,
        help="DF total update budget, e.g.200000 for a50k continuation",
    )
    args = parser.parse_args()
    config = read_json(args.config)
    if args.updates:
        if kind != "df":
            raise ValueError("LEWM uses its epoch budget")
        config["max_updates"] = args.updates
    seed = config["seed"]
    configure(seed)
    device = device_name(args.device)
    horizon = 9 if kind == "df" else 3
    training = dataset(args, "train", horizon)
    if kind == "df":
        settings = DFConfig(**config)
        settings.validate()
        model = CausalTransformer(
            width=settings.width,
            layers=settings.layers,
            heads=settings.heads,
            feedforward=settings.feedforward,
        ).to(device)
        schedule = DiffusionSchedule(
            timesteps=settings.timesteps, sampling_steps=settings.sampling_steps
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=settings.learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=settings.weight_decay,
            foreach=False,
        )
        generators = {
            name: torch.Generator().manual_seed(seed + offset)
            for name, offset in [("levels", 1701), ("noise", 2701)]
        }
        order = BatchOrder(len(training), settings.batch_size, seed)
        total = settings.max_updates
        every = settings.checkpoint_every
        batch_size = settings.batch_size
    else:
        if config["history_size"] != 3 or config["feature_dim"] != 128:
            raise ValueError("LEWM uses native128/history3")
        architecture = config["architecture"]
        model = Predictor(
            depth=architecture["depth"], dropout=architecture["dropout"]
        ).to(device)
        optim = config["optimizer"]
        batch_size = config["data"]["batch_size"]
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=optim["learning_rate_peak"],
            weight_decay=optim["weight_decay"],
            betas=tuple(optim["betas"]),
            eps=optim["epsilon"],
            foreach=False,
        )
        batches = len(training) // batch_size
        if batches < 1:
            raise ValueError("Need at least one complete batch")
        total = batches * config["schedule"]["epochs"]
        every = batches * 10
        warmup = math.ceil(total * config["schedule"]["warmup_fraction"])
        warmup = min(max(1, warmup), total - 1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda index: learning_rate_factor(min(index, total), total, warmup),
        )
        packed = pack_sequence_dataset(training).to(device)
        permutation = None
        active_epoch = None
    start = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        saved = state.get("config", state.get("recipe", {}))
        if kind == "df":
            for key in (
                "width",
                "layers",
                "heads",
                "feedforward",
                "window",
                "learning_rate",
                "warmup_updates",
                "weight_decay",
                "seed",
            ):
                if key in saved and saved[key] != config[key]:
                    raise ValueError("Resume science config changed: " + key)
        elif any(
            saved.get(key) != config[key]
            for key in (
                "architecture",
                "feature_dim",
                "history_size",
                "optimizer",
                "seed",
            )
        ):
            raise ValueError("LEWM resume architecture/optimizer changed")
        saved_data = state.get("dataset", state.get("identity", {}).get("dataset", {}))
        for key in ("horizon", "split", "arm", "effective_transform"):
            if key in saved_data and saved_data[key] != training.identity.get(key):
                raise ValueError("Resume dataset semantics changed: " + key)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start = state["completed_updates"]
        if kind == "df":
            for name, generator in generators.items():
                generator.set_state(state["generators"][name])
        else:
            scheduler.load_state_dict(state["scheduler"])
        restore_rng(state.get("rng", state.get("global_rng")))
    if args.output.exists() and not args.resume:
        raise FileExistsError("Fresh run output required")
    args.output.mkdir(parents=True, exist_ok=True)
    if not (args.output / "config.json").exists():
        write_json_new(args.output / "config.json", config)
    stop = min(total, args.steps or total)
    if not start < stop <= total:
        raise ValueError("Stop must advance within the total budget")
    model.train()
    started = time.monotonic()
    for update in range(start, stop):
        if kind == "df":
            indices = order.indices(update)
            clean = torch.from_numpy(
                np.stack([model_tokens(training[i]) for i in indices])
            ).to(device)
            rate = settings.learning_rate * min(
                1.0, (update + 1) / settings.warmup_updates
            )
            for group in optimizer.param_groups:
                group["lr"] = rate
            optimizer.zero_grad(set_to_none=True)
            noised, levels = noise_batch(
                clean, schedule, generators["levels"], generators["noise"]
            )
            terms = schedule.loss(model(noised, levels), clean, levels)
            loss = terms["total"]
        else:
            epoch, batch = divmod(update, batches)
            if active_epoch != epoch:
                generator = torch.Generator().manual_seed(seed + epoch * 1_000_003)
                permutation = torch.randperm(len(training), generator=generator)
                active_epoch = epoch
            indices = permutation[batch * batch_size : (batch + 1) * batch_size]
            features, actions, targets = packed.batch(indices)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=device.startswith("cuda"),
            ):
                prediction = model(features, actions)
                loss = torch.nn.functional.mse_loss(prediction.float(), targets.float())
            terms = {"total": loss}
            rate = optimizer.param_groups[0]["lr"]
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite predictor loss")
        loss.backward()
        if kind == "lewm":
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                config["optimizer"]["gradient_clip_norm"],
                error_if_nonfinite=True,
            )
        elif any(
            p.grad is not None and not torch.isfinite(p.grad).all()
            for p in model.parameters()
        ):
            raise FloatingPointError("Nonfinite DF gradient")
        optimizer.step()
        if kind == "lewm":
            scheduler.step()
        row = {
            "update": update + 1,
            "lr": rate,
            **{key: float(value.detach()) for key, value in terms.items()},
        }
        with (args.output / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        if update == start or (update + 1) % 100 == 0:
            print(row, flush=True)
        if (update + 1) % every == 0 or update + 1 == stop:
            checkpoint = {
                "kind": kind,
                "config": config,
                "dataset": training.identity,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "completed_updates": update + 1,
                "rng": rng_state(),
                "checkpoint_role": "final" if update + 1 == total else "intermediate",
            }
            if kind == "df":
                checkpoint["generators"] = {
                    name: g.get_state() for name, g in generators.items()
                }
            else:
                checkpoint.update(
                    scheduler=scheduler.state_dict(),
                    epoch=(update + 1) // batches,
                    batch_cursor=(update + 1) % batches,
                )
            save_checkpoint(args.output / f"step-{update+1:06d}.pt", checkpoint)
    print("Finished", stop, "updates; seconds", time.monotonic() - started)
