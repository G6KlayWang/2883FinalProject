"""Run the frozen matched-v2 planner on the three 200k seed-0 checkpoints."""

from contextlib import ExitStack
from pathlib import Path
import argparse
import fcntl
import json
import os
import time

import numpy as np
import torch
from PIL import Image

from scripts.data.file_io import sha256_file, write_json_new
from scripts.df.artifacts import load_dataset
from scripts.df.config import load_config
from scripts.df.diffusion import DiffusionSchedule
from scripts.df.extension.continuation import TARGET_UPDATES
from scripts.df.runtime import configure, controls, gpu_ownership
from scripts.encoders.environment import environment_record
from scripts.encoders.interruptions import StopRequest, stop_signals
from scripts.encoders.runtime import (
    check_resources,
    model_time_limit,
    require_single_gpu,
)
from scripts.planning.config import PlanningConfig
from scripts.planning.artifacts import load_visual_encoder
from scripts.planning.planner import run_task
from scripts.planning.simulator import PIN, simulator_class
from scripts.planning.tasks import episode_data
from scripts.planning.validation import goal_image_path, validate_tasks
from scripts.ranking.horizon_provenance import (
    validate_checkpoint_provenance,
    verify_source,
)
from scripts.ranking.prepare import PLANNING_TASK_REVISION

PROCESS_STARTED = time.monotonic()
PLANNING_TASK_COUNT = 54
PLANNING_RUN_IDS = ("A-seed0", "B-seed0", "C-seed0")
PILOT_NOTE = (
    "The unchanged recipe was pilot-checked on the 50k models; no 200k pilot was run."
)


def _validate_checkpoint_target(checkpoint: Path, run_id: str) -> None:
    if (
        run_id not in PLANNING_RUN_IDS
        or checkpoint.name != f"step-{TARGET_UPDATES:06d}.pt"
        or checkpoint.parent.name != run_id
    ):
        raise ValueError("PLANNING-004 requires the matching 200k seed-0 checkpoint")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "config",
        "df-config",
        "assets",
        "tasks",
        "simulator-source",
        "checkpoint",
        "encoder-checkpoint",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--ready-file", type=Path)
    parser.add_argument("--run-id", choices=PLANNING_RUN_IDS, required=True)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    for name in (
        "config",
        "df_config",
        "assets",
        "tasks",
        "simulator_source",
        "checkpoint",
        "encoder_checkpoint",
        "output",
    ):
        setattr(args, name, getattr(args, name).resolve())
    if args.output.exists():
        raise FileExistsError(
            "Fresh planning output required; preserve previous evidence"
        )
    _validate_checkpoint_target(args.checkpoint, args.run_id)
    verify_source(args.code_revision)

    config = PlanningConfig.load(args.config)
    df_config = load_config(args.df_config)
    configure(df_config)
    assets_sha256 = sha256_file(args.assets)
    tasks_sha256 = sha256_file(args.tasks)
    task_record = json.loads(args.tasks.read_text())
    if len(task_record.get("scopes", {}).get("matched", [])) != PLANNING_TASK_COUNT:
        raise ValueError("PLANNING-004 requires the frozen 54-task matched scope")

    with ExitStack() as stack:
        gpu_uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        stack.enter_context(gpu_ownership(gpu_uuid))
        require_single_gpu()
        gpu_name = torch.cuda.get_device_name()
        lock_path = args.checkpoint.parent.parent / (
            "." + args.run_id + ".df-extension.lock"
        )
        lock = stack.enter_context(lock_path.open("ab"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        dataset, encoder_run = load_dataset(
            args.assets, args.run_id, "validation", horizon=9
        )
        validate_tasks(
            task_record,
            dataset.prepared,
            config,
            assets_sha256=assets_sha256,
            revision=PLANNING_TASK_REVISION,
            normalizer=dataset.normalizer,
        )
        model, training = validate_checkpoint_provenance(
            run_id=args.run_id,
            checkpoint=args.checkpoint,
            df_config=df_config,
            assets_sha256=assets_sha256,
        )
        if (
            training["kind"] != "extension-200000"
            or training["update"] != TARGET_UPDATES
            or args.checkpoint.name != f"step-{TARGET_UPDATES:06d}.pt"
        ):
            raise ValueError("PLANNING-004 requires a verified 200k checkpoint")
        state = training.pop("checkpoint_state")
        verify_dataset_identity = training.pop("validate_dataset_identity")
        verify_dataset_identity(state["identity"]["dataset"], dataset.identity)
        training["checkpoint_training_identity"] = state["identity"]

        encoder = load_visual_encoder(
            args.encoder_checkpoint, encoder_run, dataset, device="cuda:0"
        )
        env = simulator_class(args.simulator_source)(resolution=224, relative=True)
        schedule = DiffusionSchedule(
            timesteps=df_config.timesteps,
            sampling_steps=df_config.sampling_steps,
        ).to("cuda:0")
        args.output.mkdir(parents=True)

        identity = {
            "run_id": args.run_id,
            "scope": "matched",
            "evaluation_code_revision": args.code_revision,
            "training_revision": training["training_revision"],
            "training": training,
            "encoder": encoder_run,
            "assets_index_sha256": assets_sha256,
            "tasks_sha256": tasks_sha256,
            "planning_recipe_digest": config.digest(),
            "simulator": PIN,
            "evaluation_gpu_uuid": gpu_uuid,
            "evaluation_gpu_name": gpu_name,
            "environment": environment_record(),
            "pilot_prerequisite": None,
            "planning_recipe_pilot_note": PILOT_NOTE,
            "feature_space_render_parity": "unmeasured;not-a-gate",
            "noise_seed_method": "encoders.rng.keyed_seed(planner_seed,planning,task_index,replan)",
            "math_thread_environment": {
                name: os.environ.get(name)
                for name in (
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "BLOSC_NTHREADS",
                )
            },
        }
        write_json_new(args.output / "identity.json", identity)
        stop = StopRequest()
        stack.enter_context(stop_signals(stop))
        stack.enter_context(model_time_limit(df_config.max_seconds))
        history = stack.enter_context((args.output / "progress.jsonl").open("x"))

        def progress(row: dict) -> None:
            history.write(json.dumps(row, allow_nan=False) + "\n")
            history.flush()
            os.fsync(history.fileno())
            print(
                "PLANNING_BLOCK",
                row["task_id"],
                row["boundary"]["block"],
                "seconds",
                row["diagnostic"]["inference_seconds"],
                flush=True,
            )

        completed, report_hashes = [], {}
        startup_seconds = time.monotonic() - PROCESS_STARTED
        if args.ready_file is not None:
            write_json_new(
                args.ready_file,
                {
                    "run_id": args.run_id,
                    "code_revision": args.code_revision,
                    "checkpoint_sha256": training["checkpoint_sha256"],
                    "tasks_sha256": tasks_sha256,
                    "assets_index_sha256": assets_sha256,
                    "gpu_uuid": gpu_uuid,
                    "pid": os.getpid(),
                    "ready_at": time.time(),
                },
            )
        began = time.monotonic()
        try:
            for original in task_record["scopes"]["matched"]:
                check_resources(args.output, controls(df_config))
                task = dict(original, _bounds=task_record["action_bounds"])
                initial, actions = episode_data(dataset.prepared, task["episode_id"])
                goal_path = goal_image_path(args.tasks.parent, task)
                with Image.open(goal_path) as image:
                    goal_image = np.asarray(image.convert("RGB"))
                write_json_new(
                    args.output / (task["task_id"] + "-started.json"),
                    {
                        "task_id": task["task_id"],
                        "started_at": time.time(),
                        "tasks_sha256": tasks_sha256,
                    },
                )
                result = run_task(
                    env,
                    model,
                    schedule,
                    encoder,
                    dataset,
                    task,
                    initial,
                    actions,
                    goal_image,
                    config,
                    device="cuda:0",
                    pilot=False,
                    progress=progress,
                    stop_requested=stop,
                )
                task_path = args.output / (task["task_id"] + ".json")
                write_json_new(task_path, result)
                report_hashes[task["task_id"]] = sha256_file(task_path)
                completed.append(result)

            elapsed = time.monotonic() - began
            report = {
                **identity,
                "status": "completed",
                "tasks": len(completed),
                "pilot_prerequisite": None,
                "success_any_count": sum(row["success_any"] for row in completed),
                "success_final_count": sum(
                    row["final"]["native_success"] for row in completed
                ),
                "clipped_components": sum(
                    row["clipped_components"] for row in completed
                ),
                "action_components": sum(row["action_components"] for row in completed),
                "startup_seconds": startup_seconds,
                "evaluation_seconds": elapsed,
                "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
                "task_report_sha256": report_hashes,
                "training_artifacts_modified": False,
            }
            write_json_new(args.output / "report.json", report)
            print("PLANNING_200K_REPORT", args.output / "report.json", flush=True)
        except BaseException as error:
            write_json_new(
                args.output / "failure.json",
                {
                    "status": "failed",
                    "exception": type(error).__name__,
                    "message": str(error),
                    "completed_tasks": len(completed),
                    "tasks_sha256": tasks_sha256,
                    "code_revision": args.code_revision,
                },
            )
            raise
        finally:
            env.close()


if __name__ == "__main__":
    main()
