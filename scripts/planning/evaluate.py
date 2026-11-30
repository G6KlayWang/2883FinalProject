"""Fixed validation-only visual-goal MPC; inference and simulation, never training."""

from contextlib import ExitStack
from pathlib import Path
import argparse
import fcntl
import json
import os
import time

PROCESS_STARTED = time.monotonic()
import numpy as np
import torch
from PIL import Image
from scripts.data.file_io import sha256_file, write_json_new
from scripts.df.artifacts import load_dataset
from scripts.df.config import load_config
from scripts.df.diffusion import DiffusionSchedule
from scripts.df.runtime import configure, controls, gpu_ownership
from scripts.encoders.environment import environment_record
from scripts.encoders.interruptions import StopRequest, stop_signals
from scripts.encoders.runtime import (
    require_single_gpu,
    check_resources,
    model_time_limit,
)
from scripts.planning.artifacts import (
    verify_evaluation_source,
    load_final_model,
    load_visual_encoder,
)
from scripts.planning.config import PlanningConfig
from scripts.planning.planner import run_task
from scripts.planning.simulator import simulator_class, PIN
from scripts.planning.tasks import episode_data
from scripts.planning.validation import validate_tasks, goal_image_path, pilot_summary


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
    parser.add_argument("--scope", choices=("pilot", "matched"), required=True)
    parser.add_argument("--pilot-reports", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(
            "Fresh planning output required; preserve previous partial evidence"
        )
    verify_evaluation_source(args.code_revision)
    config, df_config = PlanningConfig.load(args.config), load_config(args.df_config)
    configure(df_config)
    assets_sha, tasks_sha = sha256_file(args.assets), sha256_file(args.tasks)
    task_record = json.loads(args.tasks.read_text())
    pilot = None
    if args.scope == "matched":
        if args.pilot_reports is None:
            raise ValueError("Matched evaluation requires six completed pilot reports")
        pilot = pilot_summary(
            args.pilot_reports,
            task_sha256=tasks_sha,
            assets_sha256=assets_sha,
            revision=args.code_revision,
            config=config,
        )
    startup = PROCESS_STARTED
    with ExitStack() as stack:
        uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        stack.enter_context(gpu_ownership(uuid))
        require_single_gpu()
        lock = stack.enter_context(
            (
                args.checkpoint.parent.parent
                / ("." + args.checkpoint.parent.name + ".df.lock")
            ).open("ab")
        )
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dataset, run = load_dataset(args.assets, args.run_id, "validation", horizon=9)
        validate_tasks(
            task_record,
            dataset.prepared,
            config,
            assets_sha256=assets_sha,
            revision=args.code_revision,
            normalizer=dataset.normalizer,
        )
        model, training = load_final_model(
            args.checkpoint,
            df_config,
            run_id=args.run_id,
            assets_sha256=assets_sha,
            device="cuda:0",
        )
        encoder = load_visual_encoder(
            args.encoder_checkpoint, run, dataset, device="cuda:0"
        )
        env = simulator_class(args.simulator_source)(resolution=224, relative=True)
        schedule = DiffusionSchedule().to("cuda:0")
        args.output.mkdir(parents=True)
        identity = {
            "run_id": args.run_id,
            "scope": args.scope,
            "code_revision": args.code_revision,
            "training": training,
            "encoder": run,
            "assets_index_sha256": assets_sha,
            "tasks_sha256": tasks_sha,
            "planning_recipe_digest": config.digest(),
            "simulator": PIN,
            "evaluation_gpu_uuid": uuid,
            "environment": environment_record(),
            "pilot_prerequisite": pilot,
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

        def progress(row):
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

        completed, paths = [], {}
        ready_seconds = time.monotonic() - startup
        if args.ready_file is not None:
            write_json_new(
                args.ready_file,
                {
                    "run_id": args.run_id,
                    "code_revision": args.code_revision,
                    "tasks_sha256": tasks_sha,
                    "assets_index_sha256": assets_sha,
                    "gpu_uuid": uuid,
                    "pid": os.getpid(),
                    "ready_at": time.time(),
                },
            )
        began = time.monotonic()
        try:
            for original in task_record["scopes"][args.scope]:
                check_resources(args.output, controls(df_config))
                task = dict(original, _bounds=task_record["action_bounds"])
                initial, actions = episode_data(dataset.prepared, task["episode_id"])
                goal_path = goal_image_path(args.tasks.parent, task)
                goal = np.asarray(Image.open(goal_path).convert("RGB"))
                write_json_new(
                    args.output / (task["task_id"] + "-started.json"),
                    {
                        "task_id": task["task_id"],
                        "started_at": time.time(),
                        "tasks_sha256": tasks_sha,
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
                    goal,
                    config,
                    device="cuda:0",
                    pilot=args.scope == "pilot",
                    progress=progress,
                    stop_requested=stop,
                )
                path = args.output / (task["task_id"] + ".json")
                write_json_new(path, result)
                paths[task["task_id"]] = sha256_file(path)
                completed.append(result)
            elapsed = time.monotonic() - began
            sanity = all(
                r["replans"][0]["max_gradient_norm"] > 0
                and r["replans"][0].get("same_noise_max_sample_difference", 0) > 0
                for r in completed
            )
            report = {
                **identity,
                "status": "completed",
                "tasks": len(completed),
                "guidance_sanity": sanity if args.scope == "pilot" else None,
                "success_any_count": sum(r["success_any"] for r in completed),
                "success_final_count": sum(
                    r["final"]["native_success"] for r in completed
                ),
                "clipped_components": sum(r["clipped_components"] for r in completed),
                "action_components": sum(r["action_components"] for r in completed),
                "startup_seconds": ready_seconds,
                "evaluation_seconds": elapsed,
                "matched_estimate_seconds": ready_seconds
                + elapsed / len(completed) * 54,
                "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
                "task_report_sha256": paths,
                "training_artifacts_modified": False,
            }
            write_json_new(args.output / "report.json", report)
            print("PLANNING_REPORT", args.output / "report.json", flush=True)
        except BaseException as error:
            write_json_new(
                args.output / "failure.json",
                {
                    "status": "failed",
                    "exception": type(error).__name__,
                    "message": str(error),
                    "completed_tasks": len(completed),
                    "tasks_sha256": tasks_sha,
                    "code_revision": args.code_revision,
                },
            )
            raise
        finally:
            env.close()


if __name__ == "__main__":
    main()
