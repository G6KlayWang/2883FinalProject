"""Fixed CEM pilot/matched worker; validation inference only, no training."""

from contextlib import ExitStack
from pathlib import Path
import argparse
import fcntl
import json
import os
import subprocess
import time

import numpy as np
import torch
from PIL import Image

from scripts.data.file_io import sha256_file, write_json_new
from scripts.df.artifacts import load_dataset
from scripts.df.config import load_config
from scripts.df.diffusion import DiffusionSchedule
from scripts.df.runtime import RUN_IDS, configure, controls, gpu_ownership
from scripts.encoders.artifacts import identity_digest
from scripts.encoders.environment import environment_record
from scripts.encoders.interruptions import StopRequest, stop_signals
from scripts.encoders.runtime import (
    check_resources,
    model_time_limit,
    require_single_gpu,
)
from scripts.planning.artifacts import (
    encode_images,
    load_final_model,
    load_visual_encoder,
    verify_evaluation_source,
)
from scripts.planning.config import PlanningConfig
from scripts.planning.simulator import PIN, simulator_class
from scripts.planning.tasks import episode_data
from scripts.planning.validation import goal_image_path, validate_tasks
from scripts.ranking.cem.optimizer import (
    ELITE_COUNT,
    ITERATIONS,
    POPULATION_SIZE,
    STD_FLOOR,
)
from scripts.ranking.cem.planner import run_cem_task
from scripts.ranking.prepare import PLANNING_TASK_REVISION


CEM_RECIPE = {
    "name": "PLANNING-003-fixed-CEM",
    "population": POPULATION_SIZE,
    "iterations": ITERATIONS,
    "elites": ELITE_COUNT,
    "std_floor_normalized": STD_FLOOR,
    "initial_mean": "zeros-(25,2)-normalized-action-units",
    "initial_std": "ones-(25,2)-normalized-action-units",
    "refit_std": "elite-population-standard-deviation-ddof0-floor0.05",
    "warm_start": "shift-previous-mean-left-five-actions-zero-last-five-reset-std1",
    "score": "sample_known_actions-terminal-token5-squared-128d-feature-distance",
    "sampler_seed": "keyed_seed(20261130,cem-sampler,task_index,replan)-reset-each-iteration",
    "population_seed": "keyed_seed(20261130,cem-population,task_index,replan)",
    "execution": "inverse-normalize-final-mean-first-five-actions-clip-train-minmax",
    "replans": 10,
    "horizon_actions": 25,
    "optimizer_updates": 0,
}
CEM_RECIPE_DIGEST = identity_digest(CEM_RECIPE)


def verify_cem_source() -> None:
    changed = subprocess.check_output(
        [
            "git",
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            "scripts/ranking/cem",
        ],
        text=True,
    )
    if changed.strip():
        raise ValueError("Modified/untracked CEM source violates reviewed checkout")
    subprocess.run(
        ["git", "diff", "--exit-code", "HEAD", "--", "scripts/ranking/cem"],
        check=True,
    )


def validate_pilot_reports(
    root: Path,
    *,
    code_revision: str,
    tasks_sha256: str,
    assets_sha256: str,
    planning_recipe_digest: str,
) -> dict:
    reports, report_hashes, exit_hashes = [], {}, {}
    for run_id in RUN_IDS:
        run_directory = root / run_id
        report_path = run_directory / "report.json"
        exit_path = root / "exits" / (run_id + ".json")
        if not report_path.is_file() or not exit_path.is_file():
            raise ValueError(f"Missing CEM pilot report or exit receipt: {run_id}")
        report = json.loads(report_path.read_text())
        exit_record = json.loads(exit_path.read_text())
        report_sha256 = sha256_file(report_path)
        if (
            report.get("status") != "completed"
            or report.get("scope") != "pilot"
            or report.get("run_id") != run_id
            or report.get("code_revision") != code_revision
            or report.get("tasks_sha256") != tasks_sha256
            or report.get("assets_index_sha256") != assets_sha256
            or report.get("planning_recipe_digest") != planning_recipe_digest
            or report.get("cem_recipe_digest") != CEM_RECIPE_DIGEST
            or report.get("tasks") != 9
            or report.get("replans") != 90
            or report.get("action_components") != 900
            or report.get("all_outputs_finite") is not True
            or not np.isfinite(report.get("clip_fraction", float("nan")))
            or not 0 <= report["clip_fraction"] <= 1
            or not np.isfinite(
                report.get("mean_search_seconds_per_replan", float("nan"))
            )
            or report["mean_search_seconds_per_replan"] <= 0
            or exit_record.get("run_id") != run_id
            or exit_record.get("exit_code") != 0
            or exit_record.get("report_sha256") != report_sha256
            or exit_record.get("cem_recipe_digest") != CEM_RECIPE_DIGEST
            or exit_record.get("gpu_uuid") != report.get("evaluation_gpu_uuid")
        ):
            raise ValueError(
                f"CEM pilot report/exit is incomplete or mismatched: {run_id}"
            )
        reports.append(report)
        report_hashes[run_id] = report_sha256
        exit_hashes[run_id] = sha256_file(exit_path)
    action_components = sum(report["action_components"] for report in reports)
    clipped_components = sum(report["clipped_components"] for report in reports)
    replan_count = sum(report["replans"] for report in reports)
    search_seconds = sum(report["cem_search_seconds"] for report in reports)
    return {
        "report_sha256": report_hashes,
        "exit_sha256": exit_hashes,
        "pooled_clip_fraction": clipped_components / action_components,
        "mean_search_seconds_per_replan": search_seconds / replan_count,
        "tasks": sum(report["tasks"] for report in reports),
        "replans": replan_count,
        "scope": "function-and-time-readout-only-no-success-or-retuning-gate",
    }


def _pilot_readout(report: dict) -> dict:
    return {
        "run_id": report["run_id"],
        "tasks": report["tasks"],
        "replans": report["replans"],
        "clip_fraction": report["clip_fraction"],
        "mean_search_seconds_per_replan": report["mean_search_seconds_per_replan"],
        "finite": report["all_outputs_finite"],
    }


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
    parser.add_argument("--run-id", choices=RUN_IDS, required=True)
    parser.add_argument("--scope", choices=("pilot", "matched"), required=True)
    parser.add_argument("--pilot-reports", type=Path)
    parser.add_argument("--ready-file", type=Path)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("CEM output must be fresh; preserve partial evidence")
    if args.scope == "matched" and args.pilot_reports is None:
        raise ValueError("Matched CEM evaluation requires six completed pilot reports")

    verify_evaluation_source(args.code_revision)
    verify_cem_source()
    planning_config = PlanningConfig.load(args.config)
    df_config = load_config(args.df_config)
    configure(df_config)
    tasks_sha256, assets_sha256 = sha256_file(args.tasks), sha256_file(args.assets)
    tasks_record = json.loads(args.tasks.read_text())
    dataset, dataset_run = load_dataset(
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
    tasks = tasks_record["scopes"][args.scope]
    expected_tasks = 9 if args.scope == "pilot" else 54
    if len(tasks) != expected_tasks:
        raise ValueError(f"CEM {args.scope} requires exactly {expected_tasks} tasks")
    pilot_readout = None
    if args.scope == "matched":
        pilot_readout = validate_pilot_reports(
            args.pilot_reports,
            code_revision=args.code_revision,
            tasks_sha256=tasks_sha256,
            assets_sha256=assets_sha256,
            planning_recipe_digest=planning_config.digest(),
        )

    started = time.monotonic()
    with ExitStack() as stack:
        gpu_uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        stack.enter_context(gpu_ownership(gpu_uuid))
        require_single_gpu()
        checkpoint_lock = stack.enter_context(
            (args.checkpoint.parent.parent / ("." + args.run_id + ".df.lock")).open(
                "ab"
            )
        )
        fcntl.flock(checkpoint_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.checkpoint.name != "step-050000.pt":
            raise ValueError("CEM requires the final50000 DF checkpoint")
        model, training = load_final_model(
            args.checkpoint,
            df_config,
            run_id=args.run_id,
            assets_sha256=assets_sha256,
            device="cuda:0",
        )
        encoder = load_visual_encoder(
            args.encoder_checkpoint, dataset_run, dataset, device="cuda:0"
        )
        schedule = DiffusionSchedule().to("cuda:0")
        env = simulator_class(args.simulator_source)(resolution=224, relative=True)
        output = args.output
        output.mkdir(parents=True, exist_ok=False)
        identity = {
            "run_id": args.run_id,
            "scope": args.scope,
            "code_revision": args.code_revision,
            "planning_task_revision": PLANNING_TASK_REVISION,
            "planning_recipe_digest": planning_config.digest(),
            "cem_recipe": CEM_RECIPE,
            "cem_recipe_digest": CEM_RECIPE_DIGEST,
            "tasks_source_path": str(args.tasks.resolve()),
            "tasks_sha256": tasks_sha256,
            "assets_index_sha256": assets_sha256,
            "training": training,
            "encoder": dataset_run,
            "df_checkpoint_path": str(args.checkpoint.resolve()),
            "encoder_checkpoint_path": str(args.encoder_checkpoint.resolve()),
            "simulator": PIN,
            "evaluation_gpu_uuid": gpu_uuid,
            "evaluation_gpu_name": torch.cuda.get_device_name(),
            "environment": environment_record(),
            "runtime_controls": {
                "torch_intraop_threads": torch.get_num_threads(),
                "torch_interop_threads": torch.get_num_interop_threads(),
                "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                "cudnn_tf32": torch.backends.cudnn.allow_tf32,
                "math_thread_environment": {
                    name: os.environ.get(name)
                    for name in (
                        "OMP_NUM_THREADS",
                        "MKL_NUM_THREADS",
                        "OPENBLAS_NUM_THREADS",
                        "BLOSC_NTHREADS",
                    )
                },
            },
            "pilot_prerequisite": pilot_readout,
            "optimizer_updates": 0,
        }
        write_json_new(output / "identity.json", identity)
        stop = StopRequest()
        stack.enter_context(stop_signals(stop))
        stack.enter_context(model_time_limit(df_config.max_seconds))
        history = stack.enter_context((output / "progress.jsonl").open("x"))

        def progress(row):
            history.write(json.dumps(row, allow_nan=False) + "\n")
            history.flush()
            os.fsync(history.fileno())
            print(
                "CEM_BLOCK",
                args.run_id,
                row["task_id"],
                row["boundary"]["block"],
                "search_seconds",
                row["replan"]["search_seconds"],
                flush=True,
            )

        if args.ready_file is not None:
            write_json_new(
                args.ready_file,
                {
                    "run_id": args.run_id,
                    "scope": args.scope,
                    "code_revision": args.code_revision,
                    "tasks_sha256": tasks_sha256,
                    "cem_recipe_digest": CEM_RECIPE_DIGEST,
                    "gpu_uuid": gpu_uuid,
                    "pid": os.getpid(),
                    "ready_at": time.time(),
                },
            )

        completed, task_hashes = [], {}
        search_seconds = 0.0
        clipped_components, action_components = 0, 0
        try:
            for original in tasks:
                check_resources(output, controls(df_config))
                task = dict(original, _bounds=tasks_record["action_bounds"])
                initial, actions = episode_data(dataset.prepared, task["episode_id"])
                goal_path = goal_image_path(args.tasks.parent, task)
                with Image.open(goal_path) as image:
                    goal_image = np.asarray(image.convert("RGB"))
                write_json_new(
                    output / (task["task_id"] + "-started.json"),
                    {
                        "task_id": task["task_id"],
                        "started_at": time.time(),
                        "tasks_sha256": tasks_sha256,
                    },
                )
                result = run_cem_task(
                    env,
                    model,
                    schedule,
                    encoder,
                    dataset,
                    task,
                    initial,
                    actions,
                    goal_image,
                    planning_config,
                    device="cuda:0",
                    check_resources=lambda path: check_resources(
                        path, controls(df_config)
                    ),
                    resource_path=output,
                    progress=progress,
                    stop_requested=stop,
                )
                task_path = output / (task["task_id"] + ".json")
                write_json_new(task_path, result)
                task_hashes[task["task_id"]] = sha256_file(task_path)
                completed.append(result)
                search_seconds += sum(
                    row["search_seconds"] for row in result["replans"]
                )
                clipped_components += result["clipped_components"]
                action_components += result["action_components"]

            report = {
                **identity,
                "status": "completed",
                "tasks": len(completed),
                "replans": sum(len(result["replans"]) for result in completed),
                "success_any_count": sum(result["success_any"] for result in completed),
                "success_final_count": sum(
                    result["final"]["native_success"] for result in completed
                ),
                "clipped_components": clipped_components,
                "action_components": action_components,
                "clip_fraction": clipped_components / action_components,
                "cem_search_seconds": search_seconds,
                "mean_search_seconds_per_replan": search_seconds
                / sum(len(result["replans"]) for result in completed),
                "startup_seconds": time.monotonic()
                - started
                - sum(result["task_seconds"] for result in completed),
                "evaluation_seconds": sum(
                    result["task_seconds"] for result in completed
                ),
                "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
                "task_report_sha256": task_hashes,
                "all_outputs_finite": True,
                "optimizer_updates": 0,
            }
            report["pilot_readout"] = (
                _pilot_readout(report) if args.scope == "pilot" else pilot_readout
            )
            write_json_new(output / "report.json", report)
            print("CEM_REPORT", json.dumps(report, sort_keys=True), flush=True)
        except BaseException as error:
            write_json_new(
                output / "failure.json",
                {
                    "status": "failed",
                    "run_id": args.run_id,
                    "scope": args.scope,
                    "exception": type(error).__name__,
                    "message": str(error),
                    "completed_tasks": len(completed),
                    "tasks_sha256": tasks_sha256,
                    "code_revision": args.code_revision,
                    "cem_recipe_digest": CEM_RECIPE_DIGEST,
                },
            )
            raise
        finally:
            env.close()


if __name__ == "__main__":
    main()
