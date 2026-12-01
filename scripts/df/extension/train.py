"""Run one explicitly authorized DF-EXT-001 seed-0 continuation."""

from contextlib import ExitStack
import argparse
import fcntl
import json
import logging
import os
from pathlib import Path
import time

import torch

from scripts.data.file_io import sha256_file, write_json_new
from scripts.df.artifacts import load_dataset
from scripts.df.config import load_config
from scripts.df.extension.continuation import (
    ContinuationTrainer,
    ExtensionConfig,
    PARENT_UPDATES,
    TARGET_UPDATES,
    parent_directory_manifest,
)
from scripts.df.extension.provenance import (
    PARENT_TRAINING_REVISION,
    RUN_IDS,
    validate_extension_authorization,
    validate_parent_report,
    verify_extension_source,
)
from scripts.df.runtime import configure, controls, gpu_ownership
from scripts.encoders.checkpoints import load_checkpoint, replace_json
from scripts.encoders.interruptions import StopRequest, stop_signals
from scripts.encoders.runtime import check_resources, require_single_gpu
from scripts.df.train import run_identity


DEFAULT_CONFIG = Path(__file__).parents[1] / "configs/readiness.json"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    result.add_argument("--assets", type=Path, required=True)
    result.add_argument("--run-id", choices=RUN_IDS, required=True)
    result.add_argument("--parent-checkpoint", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--authorization", type=Path, required=True)
    result.add_argument("--code-revision", required=True)
    result.add_argument("--stop-at", type=int, required=True)
    result.add_argument("--resume", type=Path)
    result.add_argument("--ready-file", type=Path)
    return result


def _read_parent(
    args,
    base_config,
    extension_config,
    current_run,
    parent_report,
    parent_state,
    manifest,
    directory_sha256,
    checkpoint_sha256,
):
    parent_dir = args.parent_checkpoint.resolve().parent
    if (
        args.parent_checkpoint.name != f"step-{PARENT_UPDATES:06d}.pt"
        or parent_dir.name != args.run_id
        or args.stop_at != TARGET_UPDATES
    ):
        raise ValueError("DF-EXT-001 requires the declared 50k parent and 200k target")
    if any(item["path"].endswith(".incomplete") for item in manifest):
        raise ValueError("Original parent contains incomplete artifacts")
    parent_record = parent_report["record"]
    parent_run = parent_record["identity"]["run"]
    if (
        parent_state.get("checkpoint_role") != "final"
        or parent_state.get("config") != base_config.to_dict()
        or parent_state.get("identity", {}).get("recipe") != base_config.digest()
        or parent_run.get("code_revision") != PARENT_TRAINING_REVISION
        or parent_run.get("assets_index_sha256") != current_run["assets_index_sha256"]
        or parent_run.get("run_id") != args.run_id
        or parent_run.get("gpu_uuid") != current_run["gpu_uuid"]
        or any(
            parent_run.get(field) != current_run.get(field)
            for field in (
                "environment",
                "runtime_controls",
                "math_thread_environment",
            )
        )
        or parent_state.get("completed_updates") != PARENT_UPDATES
        or parent_state.get("attempted_updates") != PARENT_UPDATES
    ):
        raise ValueError("Parent model, recipe, environment, or GPU identity mismatch")

    authorization = validate_extension_authorization(
        args.authorization,
        revision=args.code_revision,
        config=extension_config,
        assets_sha256=current_run["assets_index_sha256"],
        run_id=args.run_id,
        parent_checkpoint_sha256=checkpoint_sha256,
    )
    record = {
        "version": 1,
        "code_revision": args.code_revision,
        "base_training_revision": PARENT_TRAINING_REVISION,
        "run_id": args.run_id,
        "assets_index_sha256": current_run["assets_index_sha256"],
        "parent_checkpoint_path": str(args.parent_checkpoint.resolve()),
        "parent_checkpoint_sha256": checkpoint_sha256,
        "parent_completed_updates": PARENT_UPDATES,
        "parent_run_identity": parent_record["identity"],
        "parent_config_digest": base_config.digest(),
        "parent_directory_manifest_before": manifest,
        "parent_directory_sha256_before": directory_sha256,
        "extension_config": extension_config.to_dict(),
        "extension_config_digest": extension_config.digest(),
        "authorization_sha256": sha256_file(args.authorization),
        "authorization_record": authorization,
    }
    return parent_record, parent_state, record


def _verify_child_resume(args, identity, extension_config, parent_record):
    if args.resume is None:
        if args.output.exists():
            raise FileExistsError("Extension output exists; preserve and inspect")
        return
    if args.resume.resolve().parent != args.output.resolve():
        raise ValueError("Resume checkpoint must be inside this fresh extension run")
    record = json.loads((args.output / "extension_record.json").read_text())
    if (
        args.resume.name != f"step-{int(args.resume.stem[5:]):06d}.pt"
        or record.get("run_id") != args.run_id
        or record.get("code_revision") != args.code_revision
        or record.get("extension_config_digest") != extension_config.digest()
        or record.get("parent_checkpoint_sha256")
        != parent_record["parent_checkpoint_sha256"]
        or record.get("parent_directory_sha256_before")
        != parent_record["parent_directory_sha256_before"]
    ):
        raise ValueError("Child resume source or parent lineage mismatch")
    run_record = json.loads((args.output / "run_record.json").read_text())
    if run_record.get("identity") != identity:
        raise ValueError("Extension resume run identity changed")


def _write_parent_integrity(
    output: Path,
    record: dict,
    parent_dir: Path,
    checkpoint: Path,
) -> bool:
    after_manifest, after_directory_sha = parent_directory_manifest(parent_dir)
    after_checkpoint_sha = next(
        (
            entry["sha256"]
            for entry in after_manifest
            if entry["path"] == checkpoint.name
        ),
        None,
    )
    unchanged = (
        after_directory_sha == record["parent_directory_sha256_before"]
        and after_manifest == record["parent_directory_manifest_before"]
        and after_checkpoint_sha == record["parent_checkpoint_sha256"]
    )
    replace_json(
        output / "parent_integrity.json",
        {
            "parent_directory_sha256_before": record["parent_directory_sha256_before"],
            "parent_directory_sha256_after": after_directory_sha,
            "parent_directory_manifest_before": record[
                "parent_directory_manifest_before"
            ],
            "parent_directory_manifest_after": after_manifest,
            "parent_checkpoint_sha256_before": record["parent_checkpoint_sha256"],
            "parent_checkpoint_sha256_after": after_checkpoint_sha,
            "unchanged": unchanged,
        },
    )
    return unchanged


def main() -> None:
    args = parser().parse_args()
    args.config, args.assets = args.config.resolve(), args.assets.resolve()
    args.parent_checkpoint = args.parent_checkpoint.resolve()
    args.output = args.output.resolve()
    parent_directory = args.parent_checkpoint.parent
    if (
        args.output == parent_directory
        or parent_directory in args.output.parents
        or args.output in parent_directory.parents
    ):
        raise ValueError("Extension output must be a separate sibling run directory")
    if args.stop_at != TARGET_UPDATES:
        raise ValueError("DF-EXT-001 only runs to 200,000 updates")
    verify_extension_source(args.code_revision)
    base_config = load_config(args.config)
    extension_config = ExtensionConfig(base_config, max_updates=TARGET_UPDATES)
    extension_config.validate()
    configure(base_config)
    args.smoke = False
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    current_run = run_identity(args, uuid)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    child_lock_path = args.output.parent / (
        "." + args.output.name + ".df-extension.lock"
    )
    parent_lock_path = args.parent_checkpoint.parent.parent / (
        "." + args.run_id + ".df.lock"
    )
    with ExitStack() as stack:
        stack.enter_context(gpu_ownership(uuid))
        require_single_gpu()
        child_lock = stack.enter_context(child_lock_path.open("ab"))
        fcntl.flock(child_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        parent_lock = stack.enter_context(parent_lock_path.open("ab"))
        fcntl.flock(parent_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dataset, _ = load_dataset(
            args.assets, args.run_id, "train", horizon=base_config.window - 1
        )
        validation, _ = load_dataset(
            args.assets,
            args.run_id,
            "validation",
            horizon=base_config.window - 1,
            prepared=dataset.prepared,
        )
        if len(dataset) != 282_093 or len(validation) != 13_534:
            raise ValueError("Pinned DF train/validation windows differ")
        extension_identity = {
            "recipe": extension_config.digest(),
            "dataset": dataset.identity,
            "run": current_run,
        }

        before_manifest, before_sha = parent_directory_manifest(
            args.parent_checkpoint.parent
        )
        parent_hashes = {entry["path"]: entry["sha256"] for entry in before_manifest}
        parent_checkpoint_sha256 = parent_hashes.get(args.parent_checkpoint.name)
        if parent_checkpoint_sha256 is None:
            raise ValueError("Parent checkpoint is absent from its directory manifest")
        parent_report = validate_parent_report(
            args.parent_checkpoint.parent,
            json.loads((args.parent_checkpoint.parent / "run_record.json").read_text())[
                "identity"
            ],
            parent_checkpoint_sha256,
        )
        parent_record = {
            "parent_checkpoint_sha256": parent_checkpoint_sha256,
            "parent_directory_sha256_before": before_sha,
        }
        _verify_child_resume(args, extension_identity, extension_config, parent_record)
        state = load_checkpoint(args.parent_checkpoint) if args.resume is None else None
        if args.resume is None:
            parent_record_full, state, extension_record = _read_parent(
                args,
                base_config,
                extension_config,
                current_run,
                parent_report,
                state,
                before_manifest,
                before_sha,
                parent_checkpoint_sha256,
            )
            if (
                parent_record_full["identity"] != parent_report["record"]["identity"]
                or extension_record["parent_directory_sha256_before"] != before_sha
            ):
                raise ValueError("Parent changed while preparing continuation")
        else:
            extension_record = json.loads(
                (args.output / "extension_record.json").read_text()
            )
            if (
                extension_record.get("parent_directory_sha256_before") != before_sha
                or extension_record.get("parent_checkpoint_sha256")
                != parent_checkpoint_sha256
            ):
                raise ValueError("Original parent changed since extension started")

        trainer = ContinuationTrainer(
            extension_config,
            dataset,
            args.output,
            current_run,
            device="cuda:0",
            parent_checkpoint=(args.parent_checkpoint if args.resume is None else None),
            parent_identity=(
                parent_report["record"]["identity"]["run"]
                if args.resume is None
                else None
            ),
            expected_parent_updates=(PARENT_UPDATES if args.resume is None else None),
            parent_state=state,
            extension_record=(extension_record if args.resume is None else None),
            resume=args.resume,
            parent_checkpoint_sha256=parent_checkpoint_sha256,
        )
        if args.resume is not None:
            stored_record = json.loads(
                (args.output / "extension_record.json").read_text()
            )
            if (
                stored_record["parent_run_identity"]
                != parent_report["record"]["identity"]
            ):
                raise ValueError(
                    "Original run identity differs from extension provenance"
                )
            trainer.extension_record = stored_record

        if args.ready_file:
            write_json_new(
                args.ready_file,
                {
                    "run_id": args.run_id,
                    "code_revision": args.code_revision,
                    "gpu_uuid": uuid,
                    "completed_updates": trainer.completed_updates,
                    "parent_checkpoint_sha256": parent_checkpoint_sha256,
                },
            )

        before_updates = trainer.completed_updates
        attempt_id = f"attempt-{time.time_ns()}"
        write_json_new(
            args.output / (attempt_id + "-started.json"),
            {
                "run_id": args.run_id,
                "code_revision": args.code_revision,
                "started_at": time.time(),
                "completed_before": before_updates,
                "stop_at": TARGET_UPDATES,
                "resume_checkpoint_sha256": trainer.resume_sha256,
            },
        )
        torch.cuda.reset_peak_memory_stats()
        stop = StopRequest()
        started = time.time()
        with stop_signals(stop):
            checkpoint = trainer.run(
                stop_at=TARGET_UPDATES,
                should_stop=stop,
                observer=lambda row: logging.info(
                    "DF_EXTENSION_UPDATE %s", json.dumps(row)
                ),
                validation_dataset=validation,
                resource_guard=lambda: check_resources(
                    args.output, controls(base_config)
                ),
            )
        parent_unchanged = _write_parent_integrity(
            args.output,
            extension_record,
            args.parent_checkpoint.parent,
            args.parent_checkpoint,
        )
        integrity = json.loads((args.output / "parent_integrity.json").read_text())
        report = {
            "status": "stopped" if stop() else "completed",
            "run_id": args.run_id,
            "code_revision": args.code_revision,
            "config_digest": extension_config.digest(),
            "completed_updates": trainer.completed_updates,
            "attempted_updates": trainer.attempted_updates,
            "completed_updates_this_attempt": trainer.completed_updates
            - before_updates,
            "model_seconds": trainer.model_seconds,
            "work_attempts": trainer.work_attempts,
            "resume_checkpoint_sha256": trainer.resume_sha256,
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_sha256": trainer.last_checkpoint_sha256,
            "parent_checkpoint_sha256_before": parent_checkpoint_sha256,
            "parent_checkpoint_sha256_after": integrity[
                "parent_checkpoint_sha256_after"
            ],
            "parent_directory_sha256_before": extension_record[
                "parent_directory_sha256_before"
            ],
            "parent_directory_sha256_after": integrity["parent_directory_sha256_after"],
            "parent_unchanged": parent_unchanged,
            "extension_checkpoint_index_sha256": sha256_file(
                args.output / "extension_checkpoints.json"
            ),
            "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
            "started_at": started,
            "finished_at": time.time(),
            "optimizer_updates_this_attempt": trainer.completed_updates
            - before_updates,
        }
        report_path = args.output / (attempt_id + "-report.json")
        write_json_new(report_path, report)
        replace_json(args.output / "extension_report.json", report)
        print("DF_EXTENSION_REPORT", json.dumps(report, sort_keys=True), flush=True)
        if not parent_unchanged:
            raise RuntimeError("Original parent run changed during continuation")
        if stop():
            raise SystemExit(130)


if __name__ == "__main__":
    main()
