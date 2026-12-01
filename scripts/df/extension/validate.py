"""Run the existing full known-action validation on a 200k extension model."""

from contextlib import ExitStack
from pathlib import Path
import argparse
import fcntl
import json
import os
import time

import torch

from scripts.data.file_io import sha256_file, write_json_new
from scripts.df.artifacts import load_dataset
from scripts.df.config import load_config
from scripts.df.diffusion import DiffusionSchedule
from scripts.df.extension.continuation import (
    ExtensionConfig,
    TARGET_UPDATES,
    validate_extension_checkpoint,
)
from scripts.df.extension.provenance import (
    EXTENSION_TRAINING_REVISION,
    RUN_IDS,
    validate_split_compatible_dataset_identity,
    verify_extension_source,
)
from scripts.df.model import CausalTransformer
from scripts.df.runtime import configure, gpu_ownership
from scripts.encoders.checkpoints import load_checkpoint
from scripts.encoders.environment import environment_record
from scripts.encoders.probes import load_probe
from scripts.encoders.runtime import model_time_limit, require_single_gpu
from scripts.df.validate import latent_prediction


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--run-id", choices=RUN_IDS, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    args.config, args.assets = args.config.resolve(), args.assets.resolve()
    args.checkpoint, args.output = args.checkpoint.resolve(), args.output.resolve()
    if args.output.exists():
        raise FileExistsError("Known-action validation output must be fresh")
    verify_extension_source(args.code_revision)
    base_config = load_config(args.config)
    extension_config = ExtensionConfig(base_config)
    configure(base_config)

    with ExitStack() as stack:
        uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        stack.enter_context(gpu_ownership(uuid))
        require_single_gpu()
        lock_path = args.checkpoint.parent.parent / (
            "." + args.run_id + ".df-extension.lock"
        )
        lock = stack.enter_context(lock_path.open("ab"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dataset, dataset_run = load_dataset(
            args.assets,
            args.run_id,
            "validation",
            horizon=base_config.window - 1,
        )
        state, extension_identity = validate_extension_checkpoint(
            args.checkpoint,
            run_id=args.run_id,
            code_revision=EXTENSION_TRAINING_REVISION,
            assets_sha256=sha256_file(args.assets),
            config=extension_config,
        )
        if extension_identity["update"] != TARGET_UPDATES:
            raise ValueError(
                "Known-action validation requires the bound 200k checkpoint"
            )
        validate_split_compatible_dataset_identity(
            state["identity"]["dataset"], dataset.identity
        )
        probe_path = Path(dataset_run["probe"]["path"])
        if (
            sha256_file(probe_path / "manifest.json")
            != dataset_run["probe"]["manifest_sha256"]
        ):
            raise ValueError("Saved pose probe manifest changed")
        probe = load_probe(probe_path, dataset_run["probe"]["identity"])
        model = CausalTransformer(
            width=base_config.width,
            layers=base_config.layers,
            heads=base_config.heads,
            feedforward=base_config.feedforward,
        ).to("cuda:0")
        model.load_state_dict(state["model"])
        model.eval().requires_grad_(False)
        schedule = DiffusionSchedule(
            timesteps=base_config.timesteps,
            sampling_steps=base_config.sampling_steps,
        ).to("cuda:0")
        with model_time_limit(base_config.max_seconds):
            report = latent_prediction(
                model,
                schedule,
                dataset,
                indices=list(range(len(dataset))),
                device="cuda:0",
                seed=base_config.validation_seed,
                stabilization_level=base_config.stabilization_level,
                probe=probe,
            )
        report.update(
            status="fixed-known-action-validation-200k",
            run_id=args.run_id,
            code_revision=EXTENSION_TRAINING_REVISION,
            evaluation_code_revision=args.code_revision,
            checkpoint_update=TARGET_UPDATES,
            checkpoint_sha256=extension_identity["checkpoint_sha256"],
            parent_checkpoint_sha256=extension_identity["parent_checkpoint_sha256"],
            extension_record_sha256=extension_identity["extension_record_sha256"],
            extension_checkpoint_index_sha256=extension_identity[
                "extension_checkpoint_index_sha256"
            ],
            assets_index_sha256=sha256_file(args.assets),
            evaluation_gpu_uuid=uuid,
            evaluation_gpu_name=torch.cuda.get_device_name(),
            evaluation_environment=environment_record(),
            optimizer_updates=0,
            generated_at=time.time(),
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json_new(args.output, report)
        print("DF_EXTENSION_KNOWN_ACTION_REPORT", args.output, flush=True)


if __name__ == "__main__":
    main()
