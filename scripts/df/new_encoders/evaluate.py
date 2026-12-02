"""Evaluate frozen DF-003 checkpoints with the existing prediction/ranking/planning cores."""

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
from scripts.df.diffusion import DiffusionSchedule
from scripts.df.model import CausalTransformer
from scripts.df.new_encoders.assets import load_dataset, read_json
from scripts.df.new_encoders.config import DEFAULT_CONFIG, load_deg200k_config
from scripts.df.new_encoders.evaluation_provenance import (
    RUN_IDS,
    TARGET_UPDATES,
    TRAINING_REVISION,
    validate_checkpoint,
    validate_dataset_split,
    verify_evaluation_source,
)
from scripts.df.runtime import configure, controls, gpu_ownership
from scripts.df.validate import latent_prediction
from scripts.encoders.environment import environment_record
from scripts.encoders.interruptions import StopRequest, stop_signals
from scripts.encoders.probes import load_probe
from scripts.encoders.rng import keyed_seed
from scripts.encoders.runtime import (
    check_resources,
    model_time_limit,
    require_single_gpu,
)
from scripts.planning.artifacts import encode_images, load_visual_encoder
from scripts.planning.baseline import copy_last_prediction
from scripts.planning.config import PlanningConfig
from scripts.planning.planner import context_tokens, run_task
from scripts.planning.simulator import PIN, reset_prefix, simulator_class
from scripts.planning.tasks import episode_data
from scripts.planning.validation import goal_image_path, validate_tasks
from scripts.ranking.candidates import SEED
from scripts.ranking.horizon_evaluate import _score_horizon
from scripts.ranking.horizon_evaluate import _encode_resized
from scripts.ranking.horizon_provenance import (
    load_frozen_candidate_inputs,
    t_moved_tasks,
)
from scripts.ranking.noise_repeat_evaluate import (
    HORIZONS as RANKING_HORIZONS,
    TOKEN_FOR_HORIZON,
    _score_task_horizons,
)
from scripts.ranking.prepare import PLANNING_TASK_REVISION
from scripts.ranking.sampling import sample_known_actions


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    subparsers = root.add_subparsers(dest="mode", required=True)
    for mode in ("prediction", "ranking", "planning"):
        item = subparsers.add_parser(mode)
        item.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        item.add_argument("--assets", type=Path, required=True)
        item.add_argument("--run-id", choices=RUN_IDS, required=True)
        item.add_argument("--checkpoint", type=Path, required=True)
        item.add_argument("--output", type=Path, required=True)
        item.add_argument("--code-revision", required=True)
        item.add_argument("--expected-gpu-uuid", required=True)
        if mode in ("ranking", "planning"):
            item.add_argument("--df001-assets", type=Path, required=True)
            item.add_argument("--tasks", type=Path, required=True)
            item.add_argument("--simulator-source", type=Path, required=True)
        if mode == "ranking":
            item.add_argument("--candidates", type=Path, required=True)
            item.add_argument("--prepared", type=Path, required=True)
            item.add_argument("--draws", type=int, choices=(1, 8), required=True)
        if mode == "planning":
            item.add_argument(
                "--planning-config",
                type=Path,
                default=Path("scripts/planning/recipe.json"),
            )
    return root


def _model(state: dict, config, device: str) -> torch.nn.Module:
    model = CausalTransformer(
        width=config.width,
        layers=config.layers,
        heads=config.heads,
        feedforward=config.feedforward,
    ).to(device)
    model.load_state_dict(state["model"])
    model.eval().requires_grad_(False)
    return model


def _load_control_inputs(args):
    _, candidate_record, outcomes, candidate_hashes = load_frozen_candidate_inputs(
        args.candidates, args.tasks, args.df001_assets
    )
    task_record = read_json(args.tasks)
    task_record["tasks_source_path"] = str(args.tasks.resolve())
    frame_index_path = args.prepared / "index.json"
    frame_index = read_json(frame_index_path)
    frames_path = args.prepared / frame_index["frames_file"]
    if (
        frame_index.get("status") != "completed"
        or frame_index.get("code_revision")
        != "30be128684ba743bcf84d1fa14628512143caf73"
        or frame_index.get("tasks_sha256") != sha256_file(args.tasks)
        or frame_index.get("assets_index_sha256") != sha256_file(args.df001_assets)
        or frame_index.get("candidate_index_sha256")
        != candidate_hashes["candidate_index_sha256"]
        or frame_index.get("candidate_sha256") != candidate_hashes["candidate_sha256"]
        or frame_index.get("outcomes_sha256") != candidate_hashes["outcomes_sha256"]
        or frame_index.get("simulator") != PIN
        or frame_index.get("frames_shape") != [54, 68, 2, 96, 96, 3]
        or frame_index.get("frames_dtype") != "uint8"
        or frame_index.get("frames_sha256") != sha256_file(frames_path)
    ):
        raise ValueError("DF-003 frozen candidate/horizon inputs changed")
    with np.load(frames_path, allow_pickle=False) as archive:
        horizon_frames = archive["frames"]
    if (
        horizon_frames.shape != (54, 68, 2, 96, 96, 3)
        or horizon_frames.dtype != np.uint8
    ):
        raise ValueError("DF-003 horizon frame cache has invalid shape/dtype")
    t_moved_tasks(outcomes["states"])
    return task_record, candidate_record, outcomes, candidate_hashes, horizon_frames


def _common_identity(args, training, encoder_identity, dataset, assets_sha, gpu_uuid):
    return {
        "run_id": args.run_id,
        "evaluation_code_revision": args.code_revision,
        "training_revision": TRAINING_REVISION,
        "training_identity": training,
        "encoder_identity": encoder_identity,
        "checkpoint_path": str(args.checkpoint.resolve()),
        "checkpoint_sha256": training["checkpoint_sha256"],
        "checkpoint_update": training["checkpoint_update"],
        "assets_index_sha256": assets_sha,
        "validation_dataset_identity": dataset.identity,
        "evaluation_gpu_uuid": gpu_uuid,
        "evaluation_gpu_name": torch.cuda.get_device_name(),
        "environment": environment_record(),
        "optimizer_updates": 0,
        "training_artifacts_modified": False,
    }


def _run_prediction(args, state, training, dataset, run, common, config):
    if training["checkpoint_update"] != TARGET_UPDATES:
        raise ValueError("Full prediction is defined only for final update 200000")
    probe_path = Path(run["probe"]["path"])
    if sha256_file(probe_path / "manifest.json") != run["probe"]["manifest_sha256"]:
        raise ValueError("Bound D/E/G pose-probe manifest changed")
    probe = load_probe(probe_path, run["probe"]["identity"])
    began = time.monotonic()
    model = _model(state, config, "cuda:0")
    schedule = DiffusionSchedule(
        timesteps=config.timesteps, sampling_steps=config.sampling_steps
    ).to("cuda:0")
    prediction = latent_prediction(
        model,
        schedule,
        dataset,
        indices=list(range(len(dataset))),
        device="cuda:0",
        seed=config.validation_seed,
        stabilization_level=config.stabilization_level,
        probe=probe,
    )
    baseline = copy_last_prediction(
        dataset, probe=probe, indices=list(range(len(dataset)))
    )
    return {
        **common,
        "status": "fixed-known-action-validation-200k",
        "windows": prediction["windows"],
        "prediction": prediction,
        "copy_last_baseline": baseline,
        "evaluation_seconds": time.monotonic() - began,
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
        "copy_last_scope": "same validation windows; last observed token-1 feature held across horizons",
    }


def _run_ranking(args, state, training, dataset, run, common, config):
    expected_draws = 8 if training["checkpoint_update"] == TARGET_UPDATES else 1
    if args.draws != expected_draws:
        raise ValueError("DF-003 ranking uses one draw at milestones and K=8 at 200k")
    (
        tasks,
        candidate_record,
        outcomes,
        candidate_hashes,
        horizon_frames,
    ) = _load_control_inputs(args)
    planning_config = PlanningConfig.load(Path("scripts/planning/recipe.json"))
    validate_tasks(
        tasks,
        dataset.prepared,
        planning_config,
        assets_sha256=sha256_file(args.df001_assets),
        revision=PLANNING_TASK_REVISION,
        normalizer=dataset.normalizer,
    )
    candidate_identity = candidate_record.get("identity", {})
    if (
        candidate_identity.get("tasks_sha256") != sha256_file(args.tasks)
        or candidate_identity.get("dataset_source")
        != dataset.prepared.manifest["source"]
        or candidate_identity.get("normalizer_digest") != dataset.normalizer.digest
        or candidate_identity.get("simulator") != PIN
    ):
        raise ValueError("DF-003 dataset does not match frozen candidate inputs")
    encoder_path = Path(run["checkpoint"])
    encoder = load_visual_encoder(encoder_path, run, dataset, device="cuda:0")
    model = _model(state, config, "cuda:0")
    schedule = DiffusionSchedule(
        timesteps=config.timesteps, sampling_steps=config.sampling_steps
    ).to("cuda:0")
    env = simulator_class(args.simulator_source)(resolution=224, relative=True)
    rows, began = [], time.monotonic()
    try:
        for task_index, (task, candidate_task) in enumerate(
            zip(tasks["scopes"]["matched"], candidate_record["tasks"])
        ):
            check_resources(args.output, controls(config))
            if (
                task["task_id"] != candidate_task["task_id"]
                or task["task_index"] != candidate_task["task_index"]
                or task["episode_id"] != candidate_task["expert_episode_id"]
            ):
                raise ValueError("DF-003 task/candidate order mismatch")
            initial, recorded_actions = episode_data(
                dataset.prepared, task["episode_id"]
            )
            frames, blocks = reset_prefix(
                env, initial, recorded_actions, task["offset"]
            )
            if not np.array_equal(env._get_obs(), np.asarray(task["start_state"])):
                raise ValueError(f"Frozen task prefix mismatch: {task['task_id']}")
            begin = max(0, len(frames) - 5)
            observed = encode_images(encoder, frames[begin:], device="cuda:0")
            context = context_tokens(observed, blocks[begin:], dataset.normalizer)
            raw_actions = np.asarray(
                [row["actions"] for row in candidate_task["candidates"]],
                dtype=np.float64,
            )
            normalized = dataset.normalizer.apply(raw_actions.reshape(-1, 2)).reshape(
                68, 5, 10
            )
            action_tensor = torch.from_numpy(normalized).to("cuda:0")
            scored_horizons = RANKING_HORIZONS if args.draws == 8 else (5,)
            draw_features = {h: [] for h in scored_horizons}
            seeds = []
            for draw in range(args.draws):
                seed = (
                    keyed_seed(SEED, "ranking-sampler", task["task_index"])
                    if draw == 0
                    else keyed_seed(
                        SEED, "ranking-sampler-repeat", task["task_index"], draw
                    )
                )
                seeds.append(seed)
                sampled = sample_known_actions(
                    model,
                    schedule,
                    context,
                    action_tensor,
                    generator=torch.Generator(device="cpu").manual_seed(seed),
                    stabilization_level=10,
                )
                for horizon in scored_horizons:
                    draw_features[horizon].append(
                        sampled[:, TOKEN_FOR_HORIZON[horizon], 10:]
                    )
            features = {
                horizon: torch.stack(draw_features[horizon])
                for horizon in scored_horizons
            }
            true = {
                5: _encode_resized(
                    encoder, outcomes["terminal_images"][task_index], device="cuda:0"
                )
            }
            if args.draws == 8:
                true.update(
                    {
                        1: _encode_resized(
                            encoder,
                            horizon_frames[task_index, :, 0],
                            device="cuda:0",
                        ),
                        2: _encode_resized(
                            encoder,
                            horizon_frames[task_index, :, 1],
                            device="cuda:0",
                        ),
                    }
                )
            with Image.open(goal_image_path(Path(args.tasks).parent, task)) as image:
                goal5 = encode_images(
                    encoder, [np.asarray(image.convert("RGB"))], device="cuda:0"
                )[0]
            goals = {5: goal5}
            if args.draws == 8:
                goals.update({1: true[1][0], 2: true[2][0]})
                horizons = _score_task_horizons(
                    features,
                    true,
                    goals,
                    outcomes["states"][task_index],
                    task,
                    candidate_task["candidates"],
                )
            else:
                horizons = {}
                states = outcomes["states"][task_index]
                for horizon in scored_horizons:
                    horizons[str(horizon)] = _score_horizon(
                        candidate_task["candidates"],
                        features[horizon][0],
                        true[horizon],
                        states[:, horizon],
                        None,
                        np.asarray(task["goal_state"], dtype=np.float64),
                        goal5,
                    )
            row = {
                "run_id": args.run_id,
                "task_id": task["task_id"],
                "task_index": task["task_index"],
                "episode_id": task["episode_id"],
                "family_id": task["family_id"],
                "offset": task["offset"],
                "draw_seeds": seeds,
                "draw0_reused_for_single_draw_tables": args.draws == 8,
                "draws": args.draws,
                "horizons": horizons,
            }
            write_json_new(args.output / (task["task_id"] + ".json"), row)
            rows.append(row)
            print("DF003_RANKING_TASK_DONE", args.run_id, task["task_id"], flush=True)
    finally:
        env.close()
    report = {
        **common,
        "status": "completed",
        "scope": "DF003-frozen-54-task-validation-ranking",
        "tasks": len(rows),
        "sample_calls": len(rows) * args.draws,
        "draws_per_task": args.draws,
        "candidate_index_sha256": candidate_hashes["candidate_index_sha256"],
        "candidate_sha256": candidate_hashes["candidate_sha256"],
        "outcomes_sha256": candidate_hashes["outcomes_sha256"],
        "horizon_index_sha256": sha256_file(args.prepared / "index.json"),
        "tasks_sha256": sha256_file(args.tasks),
        "df001_assets_index_sha256": sha256_file(args.df001_assets),
        "df003_assets_index_sha256": common["assets_index_sha256"],
        "simulator": PIN,
        "historical_ABC_reproduction_claim": False,
        "draw0_reused_for_single_draw_tables": args.draws == 8,
        "optimizer_updates": 0,
        "task_report_sha256": {
            row["task_id"]: sha256_file(args.output / (row["task_id"] + ".json"))
            for row in rows
        },
        "elapsed_seconds": time.monotonic() - began,
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
    }
    write_json_new(args.output / "report.json", report)
    return report


def _run_planning(args, state, training, dataset, run, common, config):
    if training["checkpoint_update"] != TARGET_UPDATES:
        raise ValueError("Guided planning requires the final 200000 checkpoint")
    planning_config = PlanningConfig.load(args.planning_config)
    tasks = read_json(args.tasks)
    tasks["tasks_source_path"] = str(args.tasks.resolve())
    if len(tasks.get("scopes", {}).get("matched", [])) != 54:
        raise ValueError("DF-003 planning requires the frozen matched 54-task set")
    validate_tasks(
        tasks,
        dataset.prepared,
        planning_config,
        assets_sha256=sha256_file(args.df001_assets),
        revision=PLANNING_TASK_REVISION,
        normalizer=dataset.normalizer,
    )
    encoder = load_visual_encoder(
        Path(run["checkpoint"]), run, dataset, device="cuda:0"
    )
    model = _model(state, config, "cuda:0")
    schedule = DiffusionSchedule(
        timesteps=config.timesteps, sampling_steps=config.sampling_steps
    ).to("cuda:0")
    env = simulator_class(args.simulator_source)(resolution=224, relative=True)
    identity = {
        **common,
        "scope": "matched",
        "tasks_sha256": sha256_file(args.tasks),
        "df001_assets_index_sha256": sha256_file(args.df001_assets),
        "planning_recipe_digest": planning_config.digest(),
        "simulator": PIN,
        "planning_recipe_pilot_note": "The unchanged recipe was pilot-checked on historical A/B/C 50k models; no D/E/G pilot was run.",
        "feature_space_render_parity": "unmeasured;not-a-gate",
        "pilot_prerequisite": None,
    }
    write_json_new(args.output / "identity.json", identity)
    history = (args.output / "progress.jsonl").open("x")
    completed, hashes = [], {}
    began = time.monotonic()
    stop = StopRequest()

    def progress(row: dict) -> None:
        history.write(json.dumps(row, allow_nan=False) + "\n")
        history.flush()
        os.fsync(history.fileno())
        print(
            "DF003_PLANNING_BLOCK",
            row["task_id"],
            row["boundary"]["block"],
            flush=True,
        )

    try:
        with stop_signals(stop):
            for original in tasks["scopes"]["matched"]:
                check_resources(args.output, controls(config))
                task = dict(original, _bounds=tasks["action_bounds"])
                initial, actions = episode_data(dataset.prepared, task["episode_id"])
                with Image.open(
                    goal_image_path(Path(args.tasks).parent, task)
                ) as image:
                    goal = np.asarray(image.convert("RGB"))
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
                    planning_config,
                    device="cuda:0",
                    pilot=False,
                    progress=progress,
                    stop_requested=stop,
                )
                path = args.output / (task["task_id"] + ".json")
                write_json_new(path, result)
                hashes[task["task_id"]] = sha256_file(path)
                completed.append(result)
                print(
                    "DF003_PLANNING_TASK_DONE", args.run_id, task["task_id"], flush=True
                )
    finally:
        history.close()
        env.close()
    report = {
        **identity,
        "status": "completed",
        "tasks": len(completed),
        "success_any_count": sum(row["success_any"] for row in completed),
        "success_final_count": sum(row["final"]["native_success"] for row in completed),
        "clipped_components": sum(row["clipped_components"] for row in completed),
        "action_components": sum(row["action_components"] for row in completed),
        "evaluation_seconds": time.monotonic() - began,
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
        "task_report_sha256": hashes,
        "training_artifacts_modified": False,
    }
    write_json_new(args.output / "report.json", report)
    return report


def main() -> None:
    args = parser().parse_args()
    for name in (
        "config",
        "assets",
        "checkpoint",
        "output",
        "df001_assets",
        "tasks",
        "simulator_source",
        "candidates",
        "prepared",
        "planning_config",
    ):
        value = getattr(args, name, None)
        if value is not None:
            setattr(args, name, value.resolve())
    if args.output.exists():
        raise FileExistsError("DF-003 evaluator output must be fresh")
    verify_evaluation_source(args.code_revision)
    config = load_deg200k_config(args.config)
    configure(config)
    gpu_uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if gpu_uuid != args.expected_gpu_uuid:
        raise ValueError(
            f"Evaluation GPU mismatch: expected {args.expected_gpu_uuid}, got {gpu_uuid}"
        )
    assets_sha = sha256_file(args.assets)
    with ExitStack() as stack:
        stack.enter_context(gpu_ownership(gpu_uuid))
        if require_single_gpu() != gpu_uuid:
            raise ValueError("Visible evaluation GPU differs from the leased UUID")
        run_dir = args.checkpoint.parent
        lock_path = run_dir.parent / ("." + run_dir.name + ".df003.lock")
        lock = stack.enter_context(lock_path.open("ab"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state, training = validate_checkpoint(
            args.checkpoint,
            run_id=args.run_id,
            assets_path=args.assets,
            config_path=args.config,
            expected_update=int(args.checkpoint.stem.removeprefix("step-")),
        )
        training["evaluation_revision"] = args.code_revision
        train_dataset, train_run = load_dataset(
            args.assets, args.run_id, "train", horizon=config.window - 1
        )
        dataset, run = load_dataset(
            args.assets,
            args.run_id,
            "validation",
            horizon=config.window - 1,
            prepared=train_dataset.prepared,
        )
        validate_dataset_split(state["identity"]["dataset"], dataset.identity)
        if train_dataset.identity != state["identity"]["dataset"]:
            raise ValueError("Checkpoint training dataset identity differs from assets")
        if train_run["run_id"] != run["run_id"]:
            raise ValueError("Train/validation encoder asset identities differ")
        common = _common_identity(args, training, run, dataset, assets_sha, gpu_uuid)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.mkdir(parents=True, exist_ok=False)
        with model_time_limit(config.max_seconds):
            try:
                if args.mode == "prediction":
                    report = _run_prediction(
                        args, state, training, dataset, run, common, config
                    )
                    write_json_new(args.output / "report.json", report)
                elif args.mode == "ranking":
                    report = _run_ranking(
                        args, state, training, dataset, run, common, config
                    )
                else:
                    report = _run_planning(
                        args, state, training, dataset, run, common, config
                    )
            except BaseException as error:
                write_json_new(
                    args.output / "failure.json",
                    {
                        "status": "failed",
                        "run_id": args.run_id,
                        "evaluation_code_revision": args.code_revision,
                        "checkpoint_sha256": training["checkpoint_sha256"],
                        "exception": type(error).__name__,
                        "message": str(error),
                    },
                )
                raise
        print("DF003_EVALUATION_REPORT", args.output / "report.json", flush=True)


if __name__ == "__main__":
    main()
