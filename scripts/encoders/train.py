"""Train one encoder arm or regularization weight with a readable shared recipe."""

import argparse
from pathlib import Path
from types import SimpleNamespace
import json
import time
import torch
from torch.utils.data import DataLoader
from scripts.common import (
    configure,
    device_name,
    prepared_data,
    rng_state,
    restore_rng,
    save_checkpoint,
)
from scripts.data.loader import FrameDataset
from scripts.data.file_io import read_json, write_json_new
from scripts.encoders.augment import AugmentedFrames
from scripts.encoders.frames import BatchOrder
from scripts.encoders.losses import encoder_loss
from scripts.encoders.model import build_encoder, forward_views
from scripts.encoders.optimization import learning_rate_at, make_optimizer
from scripts.encoders.rng import RandomStreams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/encoder.json"))
    parser.add_argument("--arm", choices=("A", "B", "C", "Aprime", "D", "E", "G"))
    parser.add_argument("--rho", type=float)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--steps", type=int, help="Optional bounded stop within the configured budget"
    )
    args = parser.parse_args()
    config = read_json(args.config)
    if args.arm:
        config["arm"] = args.arm
    if args.rho is not None:
        config["rho"] = args.rho
    if config["arm"] == "Aprime":
        config["rho"] = 4 * config["native_lambda"] / (1 - config["native_lambda"])
    if (
        config["arm"] not in ("A", "B", "C", "Aprime", "D", "E", "G")
        or config["rho"] <= 0
    ):
        raise ValueError("Invalid arm/weight")
    configure(config["seed"])
    device = device_name(args.device)
    prepared, _ = prepared_data(args.data_config)
    frames = FrameDataset(prepared, "train")
    augmented = AugmentedFrames(frames, config["augment"], config["seed"])
    settings = SimpleNamespace(**config["optimizer"])
    model = build_encoder(config["seed"], config["projector_hidden"]).to(device)
    optimizer = make_optimizer(model, settings)
    streams = RandomStreams(config["seed"])
    order = BatchOrder(len(frames), settings.batch_size, config["seed"])
    start = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        for key in ("arm", "rho", "seed", "projector_hidden", "augment", "optimizer"):
            if state["config"][key] != config[key]:
                raise ValueError("Resume science configuration differs: " + key)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        streams.load_state_dict(state["streams"])
        restore_rng(state["rng"])
        start = state["completed_updates"]
    else:
        if args.output.exists():
            raise FileExistsError("Fresh output required; use explicit resume")
        args.output.mkdir(parents=True)
        write_json_new(args.output / "config.json", config)
    stop = min(settings.max_updates, args.steps or settings.max_updates)
    if not start < stop <= settings.max_updates:
        raise ValueError("Stop must advance within budget")
    model.train()
    began = time.monotonic()
    for update in range(start, stop):
        keys = [(update, index) for index in order.indices(update)]
        rows = [augmented[key] for key in keys]
        first = torch.stack([row["view1"] for row in rows]).to(device)
        second = torch.stack([row["view2"] for row in rows]).to(device)
        rate = learning_rate_at(update + 1, settings)
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        z1, z2 = forward_views(model, first, second)
        terms = encoder_loss(
            z1,
            z2,
            config["arm"],
            config["rho"],
            streams,
            config["aprime_convention"],
            projections=config["projections"],
            native_lambda=config["native_lambda"],
        )
        if any(not torch.isfinite(v) for v in terms.values()):
            raise FloatingPointError("Nonfinite encoder loss")
        terms["total"].backward()
        if any(
            p.grad is not None and not torch.isfinite(p.grad).all()
            for p in model.parameters()
        ):
            raise FloatingPointError("Nonfinite gradient")
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError("Nonfinite updated parameter")
        metrics = {
            "update": update + 1,
            "lr": rate,
            **{k: float(v.detach()) for k, v in terms.items()},
        }
        with (args.output / "metrics.jsonl").open("a") as out:
            out.write(json.dumps(metrics) + "\n")
        if (update + 1) % 100 == 0 or update == start:
            print(metrics, flush=True)
        if (update + 1) % config["checkpoint_every"] == 0 or update + 1 == stop:
            save_checkpoint(
                args.output / f"step-{update+1:06d}.pt",
                {
                    "kind": "encoder",
                    "config": config,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "streams": streams.state_dict(),
                    "rng": rng_state(),
                    "completed_updates": update + 1,
                    "checkpoint_role": (
                        "final"
                        if update + 1 == settings.max_updates
                        else "intermediate"
                    ),
                },
            )
    print("Training finished", stop, "updates; seconds", time.monotonic() - began)


if __name__ == "__main__":
    main()
