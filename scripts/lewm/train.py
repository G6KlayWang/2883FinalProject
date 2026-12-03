"""Train one declared LEWM-001 seed-0 frozen-feature predictor."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from scripts.data.file_io import sha256_file
from scripts.df.artifacts import load_dataset as load_abc_dataset
from scripts.df.new_encoders.assets import load_dataset as load_deg_dataset
from scripts.lewm.config import (
    ACTION_NORMALIZER_DIGEST,
    EXPECTED_TRAIN_WINDOWS,
    EXPECTED_VALIDATION_WINDOWS,
    RECIPE,
    RUN_IDS,
    UPSTREAM_MODULE_SHA256,
    UPSTREAM_REVISION,
    recipe_digest,
)
from scripts.lewm.training import train_predictor

BASE_REVISION = "9538bcae6ab7437b3a43c63d9ca31cdbd646ac90"
ALLOWED_DELTA = {
    "scripts/lewm/README.md",
    "scripts/lewm/NOTICE.md",
    "scripts/lewm/config.py",
    "scripts/lewm/data.py",
    "scripts/lewm/model.py",
    "scripts/lewm/rollout.py",
    "scripts/lewm/training.py",
    "scripts/lewm/train.py",
    "scripts/lewm/tests/test_core.py",
}


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--run-id", choices=RUN_IDS, required=True)
    result.add_argument("--assets", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--code-revision", required=True)
    result.add_argument("--expected-gpu-uuid", required=True)
    result.add_argument("--ready-file", type=Path)
    result.add_argument("--resume", type=Path)
    result.add_argument(
        "--smoke",
        action="store_true",
        help="run the isolated 1,000-update A-seed0 checkpoint/reload smoke",
    )
    return result


def verify_source(revision: str) -> None:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if head != revision:
        raise ValueError("LEWM source revision differs from reviewed checkout HEAD")
    changed = set(
        subprocess.check_output(
            ["git", "diff", "--name-only", BASE_REVISION + "...HEAD"], text=True
        ).splitlines()
    )
    if changed != ALLOWED_DELTA:
        raise ValueError("LEWM source paths differ from the declared package")
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all"], text=True
    )
    if status.strip():
        raise ValueError("LEWM training requires a clean immutable checkout")


def load_run_datasets(assets_path: Path, run_id: str):
    index = json.loads(assets_path.read_text())
    runs = index.get("runs")
    if isinstance(runs, list):
        train, run = load_abc_dataset(assets_path, run_id, "train", horizon=3)
        validation, validation_run = load_abc_dataset(
            assets_path,
            run_id,
            "validation",
            horizon=3,
            prepared=train.prepared,
        )
    elif isinstance(runs, dict):
        train, run = load_deg_dataset(assets_path, run_id, "train", horizon=3)
        validation, validation_run = load_deg_dataset(
            assets_path,
            run_id,
            "validation",
            horizon=3,
            prepared=train.prepared,
        )
    else:
        raise ValueError("Unrecognized frozen encoder asset-index schema")
    if run != validation_run:
        raise ValueError("Train and validation datasets resolve to different encoder records")
    expected_arm, seed_text = run_id.rsplit("-seed", 1)
    if (
        run.get("run_id") != run_id
        or run.get("arm") != expected_arm
        or run.get("encoder_seed") != int(seed_text)
        or int(seed_text) != 0
        or train.identity["normalizer_digest"] != ACTION_NORMALIZER_DIGEST
        or train.identity["horizon"] != 3
        or train.identity["stride"] != 1
        or validation.identity["horizon"] != 3
        or validation.identity["stride"] != 1
        or len(train) != EXPECTED_TRAIN_WINDOWS
        or len(validation) != EXPECTED_VALIDATION_WINDOWS
    ):
        raise ValueError("LEWM encoder run, split, normalizer or window-count binding mismatch")
    transform_sha = run.get("transform_sha256")
    if (expected_arm == "C") != bool(transform_sha):
        raise ValueError("Only C must use its already-fitted saved feature transform")
    if expected_arm == "D" and (
        run.get("encoder_eligible") is not False
        or not isinstance(run.get("eligibility_exception"), dict)
    ):
        raise ValueError("D must retain its approved raw-feature eligibility exception")
    return train, validation, run


def main() -> None:
    args = parser().parse_args()
    if args.smoke and (args.run_id != "A-seed0" or args.resume or args.ready_file):
        raise ValueError("--smoke is A-seed0 only and cannot resume or use --ready-file")
    verify_source(args.code_revision)
    args.assets = args.assets.resolve()
    args.output = args.output.resolve()
    if args.resume is not None:
        args.resume = args.resume.resolve()
    if args.ready_file is not None:
        args.ready_file = args.ready_file.resolve()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.expected_gpu_uuid:
        raise ValueError("Set CUDA_VISIBLE_DEVICES to the exact expected GPU UUID")

    assets_sha256 = sha256_file(args.assets)
    train, validation, run = load_run_datasets(args.assets, args.run_id)
    if sha256_file(args.assets) != assets_sha256:
        raise ValueError("LEWM asset index changed while datasets were being verified")
    if (
        run.get("encoder_checkpoint_sha256") is None
        or run.get("encoder_config_hash") is None
        or run.get("encoder_code_revision") is None
        or not run.get("probe")
    ):
        raise ValueError("LEWM asset record is missing frozen encoder/probe lineage")

    report = train_predictor(
        run_id=args.run_id,
        train_dataset=train,
        validation_dataset=validation,
        encoder_assets=run,
        assets_sha256=assets_sha256,
        output=args.output,
        code_revision=args.code_revision,
        gpu_uuid=args.expected_gpu_uuid,
        resume=args.resume,
        ready_file=args.ready_file,
        smoke=args.smoke,
    )
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
