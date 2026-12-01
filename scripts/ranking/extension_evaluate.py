"""Evaluate one retained DF-EXT-001 checkpoint on frozen ranking candidates."""

from contextlib import ExitStack
from pathlib import Path
import argparse
import fcntl
import json
import os
import time

import numpy as np
import torch

from scripts.data.file_io import sha256_file, write_json_new
from scripts.df.artifacts import load_dataset
from scripts.df.config import load_config
from scripts.df.diffusion import DiffusionSchedule
from scripts.df.extension.continuation import (
    ExtensionConfig,
    validate_extension_checkpoint,
)
from scripts.df.extension.provenance import (
    EXTENSION_TRAINING_REVISION,
    validate_split_compatible_dataset_identity,
    verify_extension_source,
)
from scripts.df.model import CausalTransformer
from scripts.df.runtime import configure, gpu_ownership
from scripts.encoders.environment import environment_record
from scripts.encoders.runtime import model_time_limit, require_single_gpu
from scripts.encoders.checkpoints import replace_json
from scripts.planning.artifacts import (
    load_visual_encoder,
)
from scripts.planning.config import PlanningConfig
from scripts.planning.simulator import PIN, simulator_class
from scripts.planning.validation import validate_tasks
from scripts.ranking.evaluate import evaluate_run
from scripts.ranking.prepare import PLANNING_TASK_REVISION


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    for name in (
        "config",
        "df-config",
        "assets",
        "tasks",
        "simulator-source",
        "candidates",
        "checkpoint",
        "encoder-checkpoint",
        "output",
    ):
        result.add_argument("--" + name, type=Path, required=True)
    result.add_argument(
        "--run-id", choices=("A-seed0", "B-seed0", "C-seed0"), required=True
    )
    result.add_argument("--code-revision", required=True)
    result.add_argument("--ready-file", type=Path)
    return result


def _candidate_inputs(args, tasks_sha256: str, assets_sha256: str):
    index = json.loads((args.candidates / "index.json").read_text())
    candidate_path = args.candidates / "candidates.json"
    outcomes_path = args.candidates / index["outcomes_file"]
    if (
        index.get("status") != "completed"
        or index.get("code_revision") != "8a9c4b0efd182c7a516eccb9c1cda3650d4f74f6"
        or index.get("candidate_sha256") != sha256_file(candidate_path)
        or index.get("outcomes_sha256") != sha256_file(outcomes_path)
        or index.get("simulator") != PIN
        or index.get("tasks_sha256") != tasks_sha256
        or index.get("assets_index_sha256") != assets_sha256
        or Path(index["tasks_source_path"]).resolve() != args.tasks.resolve()
    ):
        raise ValueError("Frozen candidate manifest/outcomes identity mismatch")
    candidate_record = json.loads(candidate_path.read_text())
    outcomes = np.load(outcomes_path, allow_pickle=False)
    return index, candidate_record, outcomes


def main() -> None:
    args = parser().parse_args()
    args.config = args.config.resolve()
    args.df_config = args.df_config.resolve()
    args.assets = args.assets.resolve()
    args.tasks = args.tasks.resolve()
    args.simulator_source = args.simulator_source.resolve()
    args.candidates = args.candidates.resolve()
    args.checkpoint = args.checkpoint.resolve()
    args.encoder_checkpoint = args.encoder_checkpoint.resolve()
    args.output = args.output.resolve()
    if args.output.exists():
        raise FileExistsError("Ranking output must be fresh")

    verify_extension_source(args.code_revision)
    planning_config = PlanningConfig.load(args.config)
    base_config = load_config(args.df_config)
    extension_config = ExtensionConfig(base_config)
    configure(base_config)
    tasks_sha256, assets_sha256 = sha256_file(args.tasks), sha256_file(args.assets)
    index, candidate_record, outcomes = _candidate_inputs(
        args, tasks_sha256, assets_sha256
    )
    tasks_record = json.loads(args.tasks.read_text())
    tasks_record["tasks_source_path"] = str(args.tasks)

    with ExitStack() as stack:
        gpu_uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        stack.enter_context(gpu_ownership(gpu_uuid))
        require_single_gpu()
        checkpoint_lock_path = args.checkpoint.parent.parent / (
            "." + args.run_id + ".df-extension.lock"
        )
        checkpoint_lock = stack.enter_context(checkpoint_lock_path.open("ab"))
        fcntl.flock(checkpoint_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        dataset, dataset_run_identity = load_dataset(
            args.assets, args.run_id, "validation", horizon=9
        )
        validate_tasks(
            tasks_record,
            dataset.prepared,
            planning_config,
            assets_sha256=assets_sha256,
            revision=PLANNING_TASK_REVISION,
            normalizer=dataset.normalizer,
        )
        state, extension_identity = validate_extension_checkpoint(
            args.checkpoint,
            run_id=args.run_id,
            code_revision=EXTENSION_TRAINING_REVISION,
            assets_sha256=assets_sha256,
            config=extension_config,
        )
        validate_split_compatible_dataset_identity(
            state["identity"]["dataset"], dataset.identity
        )
        model = CausalTransformer(
            width=base_config.width,
            layers=base_config.layers,
            heads=base_config.heads,
            feedforward=base_config.feedforward,
        ).to("cuda:0")
        model.load_state_dict(state["model"])
        model.eval().requires_grad_(False)
        encoder = load_visual_encoder(
            args.encoder_checkpoint, dataset_run_identity, dataset, device="cuda:0"
        )
        schedule = DiffusionSchedule(
            timesteps=base_config.timesteps,
            sampling_steps=base_config.sampling_steps,
        ).to("cuda:0")
        env = simulator_class(args.simulator_source)(resolution=224, relative=True)
        stack.enter_context(model_time_limit(base_config.max_seconds))
        if args.ready_file is not None:
            write_json_new(
                args.ready_file,
                {
                    "run_id": args.run_id,
                    "code_revision": args.code_revision,
                    "checkpoint_update": extension_identity["update"],
                    "checkpoint_sha256": extension_identity["checkpoint_sha256"],
                    "gpu_uuid": gpu_uuid,
                    "pid": os.getpid(),
                    "ready_at": time.time(),
                },
            )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        try:
            training_identity = {
                "checkpoint_sha256": extension_identity["checkpoint_sha256"],
                "training_revision": EXTENSION_TRAINING_REVISION,
                "training_identity": state["identity"],
                "training_ledger_sha256": extension_identity["ledger_sha256"],
            }
            report = evaluate_run(
                run_id=args.run_id,
                tasks_record=tasks_record,
                tasks_sha256=tasks_sha256,
                candidate_record=candidate_record,
                outcomes=outcomes,
                index={
                    **index,
                    "tasks_directory": args.tasks.parent,
                    "df_checkpoint_path": args.checkpoint,
                    "encoder_checkpoint_path": args.encoder_checkpoint,
                    "candidate_index_sha256": sha256_file(
                        args.candidates / "index.json"
                    ),
                    "planning_recipe_digest": planning_config.digest(),
                },
                dataset=dataset,
                model=model,
                schedule=schedule,
                encoder=encoder,
                env=env,
                output=args.output,
                device="cuda:0",
                training_identity=training_identity,
                dataset_run_identity=dataset_run_identity,
                resource_config=base_config,
            )
            report.update(
                evaluation_code_revision=args.code_revision,
                extension_training_revision=EXTENSION_TRAINING_REVISION,
                extension_checkpoint_update=extension_identity["update"],
                extension_parent_checkpoint_sha256=extension_identity[
                    "parent_checkpoint_sha256"
                ],
                extension_record_sha256=extension_identity["extension_record_sha256"],
                extension_checkpoint_index_sha256=extension_identity[
                    "extension_checkpoint_index_sha256"
                ],
                evaluator_environment=environment_record(),
                optimizer_updates=0,
            )
            replace_json(args.output / "report.json", report)
            print(
                "DF_EXTENSION_RANKING_REPORT",
                json.dumps(report, sort_keys=True),
                flush=True,
            )
        except BaseException as error:
            args.output.mkdir(parents=True, exist_ok=True)
            write_json_new(
                args.output / "failure.json",
                {
                    "status": "failed",
                    "run_id": args.run_id,
                    "checkpoint": str(args.checkpoint),
                    "exception": type(error).__name__,
                    "message": str(error),
                    "code_revision": args.code_revision,
                    "tasks_sha256": tasks_sha256,
                },
            )
            raise
        finally:
            env.close()


if __name__ == "__main__":
    main()
