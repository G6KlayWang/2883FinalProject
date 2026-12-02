"""Fresh D/E/G seed-0 DF training from the reviewed encoder feature caches."""

import argparse
from contextlib import ExitStack
import fcntl
import json
import logging
import os
from pathlib import Path
import time

import torch

from scripts.data.file_io import sha256_file, write_json_new
from scripts.df.new_encoders.assets import load_dataset, read_json
from scripts.df.new_encoders.config import DEFAULT_CONFIG, load_deg200k_config
from scripts.df.new_encoders.provenance import (
    RUNS,
    validate_authorization,
    validate_gpu_assignment,
)
from scripts.df.runtime import configure, controls, gpu_ownership, verify_source
from scripts.df.statistics import feature_statistics
from scripts.df.training import DFTrainer
from scripts.df.validate import latent_prediction
from scripts.encoders.environment import environment_record
from scripts.encoders.interruptions import StopRequest, stop_signals
from scripts.encoders.probes import load_probe
from scripts.encoders.runtime import (
    check_resources,
    require_single_gpu,
    runtime_record,
)

TRAIN_WINDOWS = 282_093
VALIDATION_WINDOWS = 13_534
SMOKE_UPDATES = 8


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    result.add_argument("--assets", type=Path, required=True)
    result.add_argument("--run-id", choices=tuple(RUNS), required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--code-revision", required=True)
    result.add_argument("--stop-at", type=int, required=True)
    result.add_argument("--authorization", type=Path)
    result.add_argument("--smoke", action="store_true")
    result.add_argument("--prediction-check", action="store_true")
    result.add_argument("--ready-file", type=Path)
    return result


def validate_mode(args: argparse.Namespace, config, assets_sha256: str) -> None:
    if args.smoke:
        if (
            args.run_id != "D-seed0"
            or args.stop_at != SMOKE_UPDATES
            or args.authorization is not None
            or not args.prediction_check
            or "smoke" not in args.output.parts
        ):
            raise ValueError(
                "DF-003 smoke is exactly eight D-seed0 updates plus one prediction check in a fresh smoke path"
            )
        return
    if args.stop_at != config.max_updates or args.prediction_check:
        raise ValueError(
            "DF-003 production runs are fresh to 200000 updates; prediction is a separate evaluation"
        )
    if args.authorization is None:
        raise ValueError("DF-003 production requires its authorization receipt")
    validate_authorization(
        args.authorization,
        code_revision=args.code_revision,
        recipe_digest=config.digest(),
        assets_sha256=assets_sha256,
        run_id=args.run_id,
    )


def run_identity(
    args: argparse.Namespace,
    uuid: str,
    assets: dict,
    assets_sha256: str,
    authorization_sha256: str | None,
) -> dict:
    run = assets["runs"][args.run_id]
    return {
        "code_revision": args.code_revision,
        "assets_index_sha256": assets_sha256,
        "run_id": args.run_id,
        "gpu_uuid": uuid,
        "diagnostic": args.smoke,
        "encoder_checkpoint_sha256": run["encoder_checkpoint_sha256"],
        "encoder_config_hash": run["encoder_config_hash"],
        "encoder_code_revision": run["encoder_code_revision"],
        "encoder_eligibility_exception": run["eligibility_exception"],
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
        "authorization_sha256": authorization_sha256,
    }


def prediction_check(trainer: DFTrainer, dataset, run: dict) -> dict:
    probe_path = Path(run["probe"]["path"])
    manifest_path = probe_path / "manifest.json"
    if sha256_file(manifest_path) != run["probe"]["manifest_sha256"]:
        raise ValueError("Bound MLP pose-probe manifest changed")
    probe = load_probe(probe_path, run["probe"]["identity"])
    report = latent_prediction(
        trainer.model,
        trainer.schedule,
        dataset,
        indices=[0],
        device=str(trainer.device),
        seed=trainer.config.validation_seed,
        stabilization_level=trainer.config.stabilization_level,
        probe=probe,
    )
    if report["windows"] != 1 or not all(
        torch.isfinite(torch.tensor(value["feature_mse_within_arm_diagnostic"]))
        for value in report["horizons"].values()
    ):
        raise FloatingPointError("DF-003 known-action prediction smoke is nonfinite")
    report["status"] = "untrained-smoke-not-scientific-results"
    return report


def _load_window_statistics(path: Path, train, validation) -> dict:
    expected = {"train": train.identity, "validation": validation.identity}
    if path.exists():
        report = read_json(path)
        if any(
            report[split]["dataset_identity"] != identity
            for split, identity in expected.items()
        ):
            raise ValueError("Saved DF window statistics bind different datasets")
        return report
    report = {
        "train": feature_statistics(train),
        "validation": feature_statistics(validation),
    }
    write_json_new(path, report)
    return report


def main() -> None:
    args = parser().parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    config = load_deg200k_config(args.config)
    args.assets = args.assets.resolve()
    args.output = args.output.resolve()
    verify_source(args.code_revision)
    assets = read_json(args.assets)
    assets_sha256 = sha256_file(args.assets)
    if assets.get("df_training_revision") != args.code_revision:
        raise ValueError("DF-003 asset index is bound to a different training revision")
    validate_mode(args, config, assets_sha256)

    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    validate_gpu_assignment(args.run_id, uuid)
    configure(config)
    with ExitStack() as stack:
        stack.enter_context(gpu_ownership(uuid))
        require_single_gpu()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        lock_path = args.output.parent / ("." + args.output.name + ".df003.lock")
        lock = stack.enter_context(lock_path.open("ab"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.output.exists():
            raise FileExistsError(f"DF-003 output must be new: {args.output}")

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
        if len(dataset) != TRAIN_WINDOWS or len(validation) != VALIDATION_WINDOWS:
            raise ValueError("Pinned DF-003 train/validation window counts changed")

        authorization_sha256 = None if args.smoke else sha256_file(args.authorization)
        if sha256_file(args.assets) != assets_sha256 or (
            args.authorization is not None
            and sha256_file(args.authorization) != authorization_sha256
        ):
            raise ValueError("DF-003 authorization or asset input changed during setup")
        identity = run_identity(args, uuid, assets, assets_sha256, authorization_sha256)
        trainer = DFTrainer(
            config,
            dataset,
            args.output,
            identity,
            device="cuda:0",
        )
        _load_window_statistics(
            args.output / "window-feature-statistics.json", dataset, validation
        )
        started = time.time()
        attempt_id = f"attempt-000000-{time.time_ns()}"
        write_json_new(
            args.output / f"{attempt_id}-started.json",
            {
                "identity": identity,
                "stop_at": args.stop_at,
                "completed_before": 0,
                "started_at": started,
            },
        )
        if args.ready_file:
            write_json_new(
                args.ready_file,
                {
                    "code_revision": args.code_revision,
                    "config_digest": config.digest(),
                    "assets_sha256": sha256_file(args.assets),
                    "run_id": args.run_id,
                    "gpu_uuid": uuid,
                    "status": "ready",
                    "completed_updates": trainer.completed_updates,
                },
            )

        stop = StopRequest()
        with stop_signals(stop):
            checkpoint = trainer.run(
                stop_at=args.stop_at,
                should_stop=stop,
                observer=lambda row: logging.info("DF003_UPDATE %s", json.dumps(row)),
                validation_dataset=validation,
                resource_guard=lambda: check_resources(args.output, controls(config)),
            )
        if trainer.completed_updates != args.stop_at or stop():
            raise SystemExit(130 if stop() else 2)

        prediction = None
        if args.smoke:
            reloaded = DFTrainer(
                config,
                dataset,
                args.output,
                identity,
                device="cuda:0",
                resume=checkpoint,
            )
            if reloaded.completed_updates != SMOKE_UPDATES:
                raise ValueError("DF-003 smoke checkpoint reload count mismatch")
            for name, value in trainer.model.state_dict().items():
                if not torch.equal(value, reloaded.model.state_dict()[name]):
                    raise ValueError(
                        "DF-003 smoke checkpoint reload changed model state"
                    )
            prediction = prediction_check(reloaded, validation, run)

        report = {
            "status": "diagnostic" if args.smoke else "completed",
            "run_id": args.run_id,
            "code_revision": args.code_revision,
            "config_hash": config.digest(),
            "recipe_digest": config.digest(),
            "assets_sha256": assets_sha256,
            "authorization_sha256": authorization_sha256,
            "encoder_checkpoint_sha256": run["encoder_checkpoint_sha256"],
            "encoder_config_hash": run["encoder_config_hash"],
            "encoder_code_revision": run["encoder_code_revision"],
            "encoder_feature_space": "raw-projector-output",
            "encoder_feature_transform_sha256": run["transform_sha256"],
            "encoder_eligibility_exception": run["eligibility_exception"],
            "gpu_uuid": uuid,
            "environment": environment_record(),
            "runtime_controls": runtime_record(),
            "dataset_identity": dataset.identity,
            "validation_dataset_identity": validation.identity,
            "window_statistics_sha256": sha256_file(
                args.output / "window-feature-statistics.json"
            ),
            "completed_updates": trainer.completed_updates,
            "attempted_updates": trainer.attempted_updates,
            "completed_updates_this_attempt": trainer.completed_updates,
            "work_attempts": trainer.work_attempts,
            "model_seconds": trainer.model_seconds,
            "resumed_from_sha256": None,
            "checkpoint_path": str(checkpoint),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "checkpoint_role": ("diagnostic" if args.smoke else "final"),
            "prediction_check": prediction,
            "training_started_at": started,
            "training_finished_at": time.time(),
            "mean_step_seconds_this_attempt": None,
        }
        rows = [
            json.loads(line)
            for line in (args.output / "metrics.jsonl").read_text().splitlines()
        ]
        if rows:
            report["mean_step_seconds_this_attempt"] = sum(
                row["update_seconds"] for row in rows
            ) / len(rows)
        report_path = args.output / f"{attempt_id}-report.json"
        write_json_new(report_path, report)
        write_json_new(args.output / "training_report.json", report)
        print("DF003_TRAINING_REPORT", json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
