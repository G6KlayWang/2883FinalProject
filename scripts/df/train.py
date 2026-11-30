"""Explicit bounded readiness training; production requires a separate receipt."""

import argparse
import fcntl
import json
import logging
import os
from pathlib import Path
import subprocess
import time
import torch
from scripts.data.file_io import sha256_file, write_json_new
from scripts.encoders.checkpoints import replace_json, load_checkpoint
from scripts.encoders.environment import environment_record
from scripts.encoders.interruptions import StopRequest, stop_signals
from scripts.encoders.runtime import require_single_gpu, runtime_record, check_resources
from scripts.encoders.probes import load_probe
from scripts.df.artifacts import load_dataset
from scripts.df.config import load_config
from scripts.df.runtime import (
    configure,
    controls,
    gpu_ownership,
    charge_smoke,
    SMOKE_CAPS,
    validate_authorization,
    RUN_IDS,
    verify_source,
)
from scripts.df.training import DFTrainer
from scripts.df.validate import latent_prediction
from scripts.df.statistics import feature_statistics

DEFAULT_CONFIG = Path(__file__).parent / "configs/readiness.json"


def run_identity(args: argparse.Namespace, uuid: str) -> dict:
    return {
        "code_revision": args.code_revision,
        "assets_index_sha256": sha256_file(args.assets),
        "run_id": args.run_id,
        "gpu_uuid": uuid,
        "diagnostic": args.smoke,
        "environment": environment_record(),
        "runtime_controls": runtime_record(),
        "math_thread_environment": {
            name: os.environ.get(name)
            for name in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "BLOSC_NTHREADS",
            )
        },
        "authorization_sha256": None if args.smoke else sha256_file(args.authorization),
    }


def prediction_check(trainer: DFTrainer, dataset, run: dict, *, smoke: bool) -> dict:
    manifest = Path(run["probe"]["path"]) / "manifest.json"
    if sha256_file(manifest) != run["probe"]["manifest_sha256"]:
        raise ValueError("Bound MLP probe manifest changed")
    probe = load_probe(Path(run["probe"]["path"]), run["probe"]["identity"])
    result = latent_prediction(
        trainer.model,
        trainer.schedule,
        dataset,
        indices=[0],
        device=str(trainer.device),
        seed=trainer.config.validation_seed,
        stabilization_level=trainer.config.stabilization_level,
        probe=probe,
    )
    result["status"] = (
        "untrained-readiness-smoke-not-scientific-results"
        if smoke
        else "one-window-diagnostic"
    )
    return result


def finalize_training_report(args, config, dataset, identity: dict, uuid: str) -> dict:
    """Report a verified final binary without constructing a model or taking updates."""
    directory = args.output
    ledger = json.loads((directory / "run_state.json").read_text())
    digest = sha256_file(args.resume)
    state = load_checkpoint(args.resume)
    expected = {"recipe": config.digest(), "dataset": dataset.identity, "run": identity}
    count = config.max_updates
    if (
        (directory / "nonfinite-failure.json").exists()
        or state.get("kind") != "diffusion-forcing"
        or state.get("checkpoint_role") != "final"
        or state["identity"] != expected
        or ledger["identity"] != expected
        or json.loads((directory / "run_record.json").read_text())["identity"]
        != expected
        or state["config"] != config.to_dict()
        or any(
            item[key] != count
            for item in (state, ledger)
            for key in ("completed_updates", "attempted_updates")
        )
        or state["sampler_next_update"] != count
        or state["scheduler_next_update"] != count
        or ledger["last_checkpoint_name"] != args.resume.name
        or ledger["last_checkpoint_sha256"] != digest
    ):
        raise ValueError(
            "Report-only finalization requires the exact committed final DF identity/counts"
        )
    attempt = f"finalization-{time.time_ns()}"
    previous = directory / "training_report.json"
    preserved = None
    if previous.exists():
        saved = directory / (attempt + "-previous-training_report.json")
        with saved.open("xb") as handle:
            handle.write(previous.read_bytes())
            handle.flush()
            os.fsync(handle.fileno())
        preserved = {"path": str(saved), "sha256": sha256_file(saved)}
    report = {
        "status": "completed",
        "finalization_only": True,
        "code_revision": args.code_revision,
        "config_hash": config.digest(),
        "run_id": args.run_id,
        "gpu_uuid": uuid,
        "identity": expected,
        "completed_updates": count,
        "attempted_updates": count,
        "completed_updates_this_attempt": 0,
        "model_seconds": ledger["model_seconds"],
        "work_attempts": ledger["work_attempts"],
        "resumed_from_sha256": digest,
        "checkpoint": str(args.resume),
        "checkpoint_sha256": digest,
        "peak_gpu_memory_bytes_this_attempt": None,
        "mean_step_seconds_this_attempt": None,
        "training_started_at": None,
        "training_finished_at": None,
        "report_finalized_at": time.time(),
        "preserved_previous_report": preserved,
        "caveat": "Zero-update report repair; historical failures and unavailable training telemetry remain unchanged.",
    }
    write_json_new(directory / (attempt + "-report.json"), report)
    replace_json(previous, report)
    if args.ready_file:
        write_json_new(
            args.ready_file,
            {
                "code_revision": args.code_revision,
                "config_hash": config.digest(),
                "gpu_uuid": uuid,
                "completed_updates": count,
            },
        )
    return report


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    result.add_argument("--assets", type=Path, required=True)
    result.add_argument("--run-id", choices=RUN_IDS, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--code-revision", required=True)
    result.add_argument("--stop-at", type=int, required=True)
    result.add_argument("--resume", type=Path)
    mode = result.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--authorization", type=Path)
    result.add_argument("--prediction-check", action="store_true")
    result.add_argument("--finalize-only", action="store_true")
    result.add_argument("--lease-fd", type=int)
    result.add_argument("--ready-file", type=Path)
    return result


def main() -> None:
    args = parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG, format="%(asctime)s %(levelname)s %(message)s"
    )
    config = load_config(args.config)
    verify_source(args.code_revision)
    if args.finalize_only and (
        args.smoke
        or args.resume is None
        or args.stop_at != config.max_updates
        or args.prediction_check
    ):
        raise ValueError(
            "--finalize-only requires production final checkpoint resume/full target and no prediction work"
        )
    args.assets = args.assets.resolve()
    args.output = args.output.resolve()
    if args.smoke:
        if (
            args.run_id not in SMOKE_CAPS
            or not 1 <= args.stop_at <= SMOKE_CAPS[args.run_id]
            or not args.output.name.startswith("diagnostic-")
        ):
            raise ValueError(
                "Smoke requires diagnostic output and fixed A16/B8/C8 seed0 caps"
            )
    else:
        validate_authorization(
            args.authorization,
            revision=args.code_revision,
            recipe_digest=config.digest(),
        )
        if not 1 <= args.stop_at <= config.max_updates:
            raise ValueError("Invalid explicit production stop target")
    configure(config)
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    with gpu_ownership(uuid, args.lease_fd):
        require_single_gpu()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with (args.output.parent / ("." + args.output.name + ".df.lock")).open(
            "ab"
        ) as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            dataset, run = load_dataset(
                args.assets, args.run_id, "train", horizon=config.window - 1
            )
            validation, _ = load_dataset(
                args.assets,
                args.run_id,
                "validation",
                horizon=config.window - 1,
                prepared=dataset.prepared,
            )
            if len(dataset) != 282093 or len(validation) != 13534:
                raise ValueError("Pinned phase0 DF window population differs")
            identity = run_identity(args, uuid)
            if args.finalize_only:
                report = finalize_training_report(args, config, dataset, identity, uuid)
                print(
                    "DF_FINALIZATION_REPORT",
                    json.dumps(report, sort_keys=True),
                    flush=True,
                )
                return
            trainer = DFTrainer(
                config,
                dataset,
                args.output,
                identity,
                device="cuda:0",
                resume=args.resume,
                charge_attempt=(
                    (lambda: charge_smoke(args.assets, args.run_id))
                    if args.smoke
                    else None
                ),
            )
            statistics_path = args.output / "window-feature-statistics.json"
            if not statistics_path.exists():
                write_json_new(
                    statistics_path,
                    {
                        "train": feature_statistics(dataset),
                        "validation": feature_statistics(validation),
                    },
                )
            else:
                saved_statistics = json.loads(statistics_path.read_text())
                if (
                    saved_statistics["train"]["dataset_identity"] != dataset.identity
                    or saved_statistics["validation"]["dataset_identity"]
                    != validation.identity
                ):
                    raise ValueError("Window-statistic dataset identity changed")
            before = trainer.completed_updates
            attempt = f"attempt-{before:06d}-{time.time_ns()}"
            write_json_new(
                args.output / (attempt + "-started.json"),
                {
                    "identity": identity,
                    "stop_at": args.stop_at,
                    "completed_before": before,
                },
            )
            torch.cuda.reset_peak_memory_stats()
            if args.ready_file:
                write_json_new(
                    args.ready_file,
                    {
                        "code_revision": args.code_revision,
                        "config_hash": config.digest(),
                        "gpu_uuid": uuid,
                        "completed_updates": before,
                    },
                )
            stop = StopRequest()
            started = time.time()
            with stop_signals(stop):
                checkpoint = trainer.run(
                    stop_at=args.stop_at,
                    should_stop=stop,
                    observer=lambda row: logging.info("DF_UPDATE %s", json.dumps(row)),
                    validation_dataset=validation,
                    resource_guard=lambda: check_resources(
                        args.output, controls(config)
                    ),
                )
            report = {
                "status": (
                    "stopped"
                    if stop()
                    else ("diagnostic" if args.smoke else "completed")
                ),
                "code_revision": args.code_revision,
                "config_hash": config.digest(),
                "run_id": args.run_id,
                "gpu_uuid": uuid,
                "completed_updates": trainer.completed_updates,
                "attempted_updates": trainer.attempted_updates,
                "completed_updates_this_attempt": trainer.completed_updates - before,
                "model_seconds": trainer.model_seconds,
                "work_attempts": trainer.work_attempts,
                "resumed_from_sha256": trainer.resume_sha256,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": sha256_file(checkpoint),
                "peak_gpu_memory_bytes_this_attempt": torch.cuda.max_memory_allocated(),
                "mean_step_seconds_this_attempt": None,
                "training_started_at": started,
                "training_finished_at": time.time(),
                "caveat": (
                    "Readiness smoke is not a scientific DF result"
                    if args.smoke
                    else "Final fixed-step checkpoint; no model selection"
                ),
            }
            rows = [
                json.loads(line)
                for line in (args.output / "metrics.jsonl").read_text().splitlines()
            ]
            used = [row["update_seconds"] for row in rows if row["update"] > before]
            if used:
                report["mean_step_seconds_this_attempt"] = sum(used) / len(used)
            if args.prediction_check and not stop():
                result = prediction_check(trainer, validation, run, smoke=args.smoke)
                write_json_new(args.output / (attempt + "-prediction.json"), result)
                report["prediction_report"] = str(
                    args.output / (attempt + "-prediction.json")
                )
            write_json_new(args.output / (attempt + "-report.json"), report)
            replace_json(args.output / "training_report.json", report)
            print("DF_TRAINING_REPORT", json.dumps(report, sort_keys=True), flush=True)
            if stop():
                raise SystemExit(130)


if __name__ == "__main__":
    main()
