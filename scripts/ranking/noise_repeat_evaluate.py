"""Evaluate eight paired sampler-noise draws for one frozen checkpoint."""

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
from scripts.df.runtime import RUN_IDS, configure, controls, gpu_ownership
from scripts.encoders.environment import environment_record
from scripts.encoders.rng import keyed_seed
from scripts.encoders.runtime import (
    check_resources,
    model_time_limit,
    require_single_gpu,
)
from scripts.planning.artifacts import encode_images, load_visual_encoder
from scripts.planning.config import PlanningConfig
from scripts.planning.planner import context_tokens
from scripts.planning.simulator import PIN, reset_prefix, simulator_class, state_errors
from scripts.planning.tasks import episode_data
from scripts.planning.validation import goal_image_path, validate_tasks
from scripts.ranking.candidates import SEED
from scripts.ranking.evaluate import _rank
from scripts.ranking.horizon_evaluate import (
    TOKEN_FOR_HORIZON,
    _encode_resized,
)
from scripts.ranking.horizon_provenance import (
    load_frozen_candidate_inputs,
    validate_checkpoint_provenance,
    verify_source,
)
from scripts.ranking.prepare import PLANNING_TASK_REVISION
from scripts.ranking.sampling import sample_known_actions

RANKING002_REVISION = "30be128684ba743bcf84d1fa14628512143caf73"
PRIMARY_RUNS = ("A-seed0", "B-seed0", "C-seed0", "A-seed1", "B-seed1", "C-seed1")
SECONDARY_RUNS = ("A-seed0", "B-seed0", "C-seed0")
RUNS = PRIMARY_RUNS + tuple(run for run in SECONDARY_RUNS if run not in PRIMARY_RUNS)
HORIZONS = (1, 2, 5)
DRAWS = 8
AVERAGE_COUNTS = (2, 4, 8)
TOKEN5_RTOL = 1e-5
PLANNING_TASK_COUNT = 54
CANDIDATE_COUNT = 68
RECORDED_CANDIDATE_COUNT = 64


def variance_split(distances: np.ndarray) -> dict:
    """Return the frozen two-way finite-pool variance decomposition."""
    values = np.asarray(distances, dtype=np.float64)
    if values.shape != (DRAWS, CANDIDATE_COUNT) or not np.isfinite(values).all():
        raise ValueError("Variance input must be finite with shape (8,68)")
    recorded = values[:, :RECORDED_CANDIDATE_COUNT]
    grand = float(recorded.mean())
    candidate_means = recorded.mean(axis=0)
    draw_means = recorded.mean(axis=1)
    residual = (
        recorded
        - candidate_means[None, :]
        - draw_means[:, None]
        + grand
    )
    candidate_variance = float(
        np.square(candidate_means - grand).sum()
        / (RECORDED_CANDIDATE_COUNT - 1)
    )
    draw_variance = float(np.square(draw_means - grand).sum() / (DRAWS - 1))
    residual_variance = float(
        np.square(residual).sum()
        / ((DRAWS - 1) * (RECORDED_CANDIDATE_COUNT - 1))
    )
    candidate_signal = max(0.0, candidate_variance - residual_variance / DRAWS)
    denominator_one = candidate_signal + residual_variance
    denominator_eight = candidate_signal + residual_variance / DRAWS
    return {
        "candidate_mean_variance": candidate_variance,
        "draw_mean_variance": draw_variance,
        "residual_variance": residual_variance,
        "candidate_signal_variance": candidate_signal,
        "rho_1": candidate_signal / denominator_one if denominator_one > 0 else None,
        "rho_8": (
            candidate_signal / denominator_eight if denominator_eight > 0 else None
        ),
        "zero_denominator": denominator_one == 0 or denominator_eight == 0,
        "variance_population": "first64-recorded-candidates;finite-fixed-pool",
    }


def _checkpoint_target(run_id: str, checkpoint: Path) -> tuple[str, int]:
    if run_id not in RUNS or checkpoint.parent.name != run_id:
        raise ValueError("Checkpoint run directory does not match an allowed run ID")
    if checkpoint.name == "step-050000.pt" and run_id in PRIMARY_RUNS:
        return "final-50000", 50_000
    if checkpoint.name == "step-200000.pt" and run_id in SECONDARY_RUNS:
        return "extension-200000", 200_000
    raise ValueError("Checkpoint update is incompatible with the requested run ID")


def _validate_reference_report(
    path: Path, run_id: str, training_identity: dict, input_identity: dict
) -> dict:
    report = json.loads(path.read_text())
    if (
        report.get("status") != "completed"
        or report.get("run_id") != run_id
        or report.get("evaluation_code_revision") != RANKING002_REVISION
        or report.get("checkpoint_sha256") != training_identity["checkpoint_sha256"]
        or report.get("tasks") != PLANNING_TASK_COUNT
        or report.get("sample_calls") != PLANNING_TASK_COUNT
        or report.get("candidate_index_sha256")
        != input_identity["candidate_index_sha256"]
        or report.get("candidate_sha256") != input_identity["candidate_sha256"]
        or report.get("tasks_sha256") != input_identity["tasks_sha256"]
        or report.get("assets_index_sha256") != input_identity["assets_index_sha256"]
    ):
        raise ValueError("RANKING-002 report is not bound to this run/checkpoint/inputs")
    return report


def _load_reference_task(
    report: dict,
    report_path: Path,
    task: dict,
    run_id: str,
    cache: dict[str, dict],
) -> dict:
    task_id = task["task_id"]
    if task_id in cache:
        return cache[task_id]
    expected_hash = report.get("task_report_sha256", {}).get(task_id)
    if not expected_hash:
        raise ValueError(f"RANKING-002 report has no task hash: {task_id}")
    task_path = report_path.parent / f"{task_id}.json"
    if sha256_file(task_path) != expected_hash:
        raise ValueError(f"RANKING-002 task report hash mismatch: {task_id}")
    row = json.loads(task_path.read_text())
    expected_identity = {
        "task_id": task_id,
        "run_id": run_id,
        "task_index": task["task_index"],
        "episode_id": task["episode_id"],
        "family_id": task["family_id"],
        "offset": task["offset"],
    }
    if any(row.get(key) != expected for key, expected in expected_identity.items()):
        raise ValueError(f"RANKING-002 task report identity mismatch: {task_id}")
    result = {"row": row, "sha256": expected_hash}
    cache[task_id] = result
    return result


def _draw_zero_reference_check(
    predicted: np.ndarray,
    archived: np.ndarray,
    *,
    task_id: str,
    horizon: int,
    rank: float,
    archived_rank: float,
) -> dict:
    if predicted.shape != (CANDIDATE_COUNT,) or archived.shape != (CANDIDATE_COUNT,):
        raise ValueError(
            f"RANKING-002 horizon-{horizon} reference must contain 68 distances"
        )
    if not np.isfinite(predicted).all() or not np.isfinite(archived).all():
        raise FloatingPointError("Nonfinite draw-zero reference distance")
    delta = np.abs(predicted - archived)
    relative = delta / np.maximum(np.abs(archived), np.finfo(np.float64).tiny)
    all_close = bool(np.allclose(predicted, archived, rtol=TOKEN5_RTOL, atol=0.0))
    return {
        "task_id": task_id,
        "horizon": horizon,
        "max_absolute_distance_difference": float(delta.max()),
        "max_relative_distance_difference": float(relative.max()),
        "changed_expert_rank_count": int(rank != archived_rank),
        "all_68_within_rtol_1e_5_no_atol": all_close,
        "new_expert_rank": rank,
        "archived_expert_rank": archived_rank,
        "passed": bool(all_close and rank == archived_rank),
    }


def _check_draw_zero_all_horizons(
    horizons: dict,
    reference_task: dict,
    candidates: list[dict],
    task_id: str,
) -> dict[str, dict]:
    archived_task = reference_task["row"]
    archived_candidates = archived_task["horizons"]["5"]["candidates"]
    if len(archived_candidates) != CANDIDATE_COUNT:
        raise ValueError("RANKING-002 candidate order must contain 68 rows")
    for index, (archived, candidate) in enumerate(zip(archived_candidates, candidates)):
        if (
            archived.get("candidate_index") != index
            or archived.get("label") != candidate.get("label")
        ):
            raise ValueError(f"RANKING-002 candidate order mismatch: {task_id}/{index}")

    checks = {}
    for horizon in HORIZONS:
        reference = archived_task["horizons"][str(horizon)]
        archived_distances = np.asarray(
            reference.get("predicted_feature_distances"), dtype=np.float64
        )
        current_distances = np.asarray(
            horizons[str(horizon)]["single_draw_distances"][0], dtype=np.float64
        )
        current_rank = _rank(current_distances[:RECORDED_CANDIDATE_COUNT], 0)
        checks[str(horizon)] = _draw_zero_reference_check(
            current_distances,
            archived_distances,
            task_id=task_id,
            horizon=horizon,
            rank=current_rank,
            archived_rank=reference["expert_rank_predicted_recorded64"],
        )
    return checks


def _physical_candidates(
    candidates: list[dict],
    states: np.ndarray,
    horizon_goal: np.ndarray | None,
    five_goal: np.ndarray,
) -> list[dict]:
    rows = []
    for index, candidate in enumerate(candidates):
        state = states[index].astype(np.float64)
        rows.append(
            {
                "candidate_index": index,
                "label": candidate["label"],
                "physical_to_horizon_goal": (
                    state_errors(state, horizon_goal) if horizon_goal is not None else None
                ),
                "physical_to_five_block_goal": state_errors(state, five_goal),
            }
        )
    return rows


def _averaged_distances(
    features: torch.Tensor, distances: torch.Tensor, goal: torch.Tensor
) -> dict:
    result = {}
    for count in AVERAGE_COUNTS:
        mean_distance = distances[:count].mean(dim=0)
        mean_feature = features[:count].mean(dim=0)
        distance_of_mean = (mean_feature - goal).square().sum(-1)
        if not torch.isfinite(mean_distance).all() or not torch.isfinite(distance_of_mean).all():
            raise FloatingPointError("Nonfinite averaged feature distance")
        result[str(count)] = {
            "mean_distance": mean_distance.detach().cpu().numpy().tolist(),
            "distance_of_mean_feature": distance_of_mean.detach()
            .cpu()
            .numpy()
            .tolist(),
        }
    return result


def _score_task_horizons(
    features_by_horizon: dict[int, torch.Tensor],
    true_features: dict[int, torch.Tensor],
    goal_features: dict[int, torch.Tensor],
    states: np.ndarray,
    task: dict,
    candidates: list[dict],
) -> dict:
    scored = {}
    for horizon in HORIZONS:
        features = features_by_horizon[horizon]
        goal = goal_features[horizon]
        distances = (features - goal[None, None, :]).square().sum(-1)
        true_distances = (
            true_features[horizon] - goal[None, :]
        ).square().sum(-1)
        if not torch.isfinite(distances).all() or not torch.isfinite(true_distances).all():
            raise FloatingPointError(f"Nonfinite noise-repeat distances at horizon {horizon}")
        averaged = _averaged_distances(features, distances, goal)
        horizon_state_goal = (
            states[0, horizon].astype(np.float64) if horizon < 5 else None
        )
        physical = _physical_candidates(
            candidates,
            states[:, horizon],
            horizon_state_goal,
            np.asarray(task["goal_state"], dtype=np.float64),
        )
        distance_array = distances.detach().cpu().numpy()
        scored[str(horizon)] = {
            "single_draw_distances": distance_array.tolist(),
            "averaged_distances": averaged,
            "true_feature_distances": true_distances.detach().cpu().numpy().tolist(),
            "physical_candidates": physical,
            "variance_split": variance_split(distance_array),
            "distance_units": "squared-euclidean-in-model-feature-space",
        }
    return scored


def evaluate(
    *,
    run_id: str,
    tasks_record: dict,
    candidate_record: dict,
    outcomes: dict,
    horizon_frames: np.ndarray,
    dataset,
    model,
    schedule,
    encoder,
    env,
    output: Path,
    device: str,
    training_identity: dict,
    encoder_identity: dict,
    source_identity: dict,
    reference_report: Path,
    resource_config,
) -> dict:
    tasks = tasks_record["scopes"]["matched"]
    candidate_tasks = candidate_record["tasks"]
    if len(tasks) != PLANNING_TASK_COUNT or len(candidate_tasks) != PLANNING_TASK_COUNT:
        raise ValueError("Noise-repeat requires the frozen 54 matched tasks")
    if (
        outcomes["states"].shape != (54, 68, 6, 7)
        or outcomes["terminal_images"].shape != (54, 68, 96, 96, 3)
    ):
        raise ValueError("Frozen candidate outcome arrays have invalid shapes")
    reference = _validate_reference_report(
        reference_report, run_id, training_identity, source_identity
    )
    reference_cache = {}
    output.mkdir(parents=True, exist_ok=False)
    history_path = output / "progress.jsonl"
    started = time.monotonic()
    rows = []
    for task_index, (task, candidate_task) in enumerate(zip(tasks, candidate_tasks)):
        check_resources(output, controls(resource_config))
        if (
            candidate_task.get("task_id") != task["task_id"]
            or candidate_task.get("task_index") != task["task_index"]
            or candidate_task.get("expert_episode_id") != task["episode_id"]
            or len(candidate_task.get("candidates", [])) != CANDIDATE_COUNT
        ):
            raise ValueError("Candidate task order/count differs from frozen tasks")
        initial, recorded_actions = episode_data(
            dataset.prepared, task["episode_id"]
        )
        frames, blocks = reset_prefix(env, initial, recorded_actions, task["offset"])
        if not np.array_equal(env._get_obs(), np.asarray(task["start_state"])):
            raise ValueError(f"Prefix start state mismatch: {task['task_id']}")
        history_start = max(0, len(frames) - 5)
        observed = encode_images(encoder, frames[history_start:], device=device)
        context = context_tokens(
            observed, blocks[history_start:], dataset.normalizer
        )
        raw_actions = np.asarray(
            [row["actions"] for row in candidate_task["candidates"]],
            dtype=np.float64,
        )
        if raw_actions.shape != (CANDIDATE_COUNT, 25, 2):
            raise ValueError("Frozen candidates must have shape (68,25,2)")
        normalized_actions = dataset.normalizer.apply(raw_actions.reshape(-1, 2)).reshape(
            CANDIDATE_COUNT, 5, 10
        )
        action_tensor = torch.from_numpy(normalized_actions).to(device)
        draw_features: dict[int, list[torch.Tensor]] = {
            horizon: [] for horizon in HORIZONS
        }
        draw_seeds = []
        for draw in range(DRAWS):
            if draw == 0:
                seed = keyed_seed(SEED, "ranking-sampler", task["task_index"])
            else:
                seed = keyed_seed(
                    SEED,
                    "ranking-sampler-repeat",
                    task["task_index"],
                    draw,
                )
            draw_seeds.append(seed)
            generator = torch.Generator(device="cpu").manual_seed(seed)
            sampled = sample_known_actions(
                model,
                schedule,
                context,
                action_tensor,
                generator=generator,
                stabilization_level=10,
            )
            for horizon in HORIZONS:
                draw_features[horizon].append(
                    sampled[:, TOKEN_FOR_HORIZON[horizon], 10:]
                )

        features_by_horizon = {
            horizon: torch.stack(draw_features[horizon], dim=0)
            for horizon in HORIZONS
        }
        true_features = {
            1: _encode_resized(
                encoder, horizon_frames[task_index, :, 0], device=device
            ),
            2: _encode_resized(
                encoder, horizon_frames[task_index, :, 1], device=device
            ),
            5: _encode_resized(
                encoder, outcomes["terminal_images"][task_index], device=device
            ),
        }
        with Image.open(
            goal_image_path(Path(tasks_record["tasks_source_path"]).parent, task)
        ) as image:
            frozen_goal = encode_images(
                encoder, [np.asarray(image.convert("RGB"))], device=device
            )[0]
        goal_features = {
            1: true_features[1][0],
            2: true_features[2][0],
            5: frozen_goal,
        }
        state_rows = outcomes["states"][task_index]
        horizons = _score_task_horizons(
            features_by_horizon,
            true_features,
            goal_features,
            state_rows,
            task,
            candidate_task["candidates"],
        )
        reference_task = _load_reference_task(
            reference,
            reference_report,
            task,
            run_id,
            reference_cache,
        )
        draw_zero_checks = _check_draw_zero_all_horizons(
            horizons,
            reference_task,
            candidate_task["candidates"],
            task["task_id"],
        )
        draw_zero_check = draw_zero_checks["5"]
        if not all(check["passed"] for check in draw_zero_checks.values()):
            row = {
                "run_id": run_id,
                "task_id": task["task_id"],
                "task_index": task["task_index"],
                "episode_id": task["episode_id"],
                "family_id": task["family_id"],
                "offset": task["offset"],
                "draw_seeds": draw_seeds,
                "draw0_reference_check": draw_zero_check,
                "draw0_reference_checks_by_horizon": draw_zero_checks,
                "horizons": horizons,
            }
            write_json_new(output / (task["task_id"] + ".json"), row)
            raise ValueError("Draw-0 RANKING-002 reproduction failed")
        moved = {}
        start_position = state_rows[0, 0, 2:4].astype(np.float64)
        for horizon in HORIZONS:
            end_position = state_rows[0, horizon, 2:4].astype(np.float64)
            moved[str(horizon)] = bool(
                np.linalg.norm(end_position - start_position) > 1.0
            )
        row = {
            "run_id": run_id,
            "task_id": task["task_id"],
            "task_index": task["task_index"],
            "episode_id": task["episode_id"],
            "family_id": task["family_id"],
            "offset": task["offset"],
            "context_tokens": len(context),
            "draw_seeds": draw_seeds,
            "T_moved_over_1px": moved,
            "draw0_reference_check": draw_zero_check,
            "draw0_reference_checks_by_horizon": draw_zero_checks,
            "reference_task_sha256": reference["task_report_sha256"][task["task_id"]],
            "horizons": horizons,
        }
        task_path = output / (task["task_id"] + ".json")
        write_json_new(task_path, row)
        rows.append(row)
        with history_path.open("a" if history_path.exists() else "x") as stream:
            stream.write(json.dumps({"task_id": task["task_id"], "done": True}) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        print("NOISE_REPEAT_TASK_DONE", run_id, task["task_id"], flush=True)

    report = {
        "status": "completed",
        "run_id": run_id,
        "evaluation_code_revision": source_identity["evaluation_revision"],
        "training_revision": training_identity["training_revision"],
        "training_identity": training_identity,
        "encoder_identity": encoder_identity,
        "df_recipe_digest": training_identity["recipe_digest"],
        "checkpoint_sha256": training_identity["checkpoint_sha256"],
        "checkpoint_path": source_identity["checkpoint_path"],
        "reference_report_sha256": sha256_file(reference_report),
        "reference_code_revision": RANKING002_REVISION,
        "tasks_sha256": source_identity["tasks_sha256"],
        "assets_index_sha256": source_identity["assets_index_sha256"],
        "candidate_index_sha256": source_identity["candidate_index_sha256"],
        "candidate_sha256": source_identity["candidate_sha256"],
        "horizon_index_sha256": source_identity["horizon_index_sha256"],
        "horizon_preparation_revision": source_identity[
            "horizon_preparation_revision"
        ],
        "hdf5_sha256": source_identity["hdf5_sha256"],
        "simulator_source": source_identity["simulator_source"],
        "simulator": PIN,
        "evaluation_gpu_uuid": source_identity["evaluation_gpu_uuid"],
        "expected_evaluation_gpu_uuid": source_identity["expected_gpu_uuid"],
        "evaluation_gpu_name": torch.cuda.get_device_name(),
        "environment": environment_record(),
        "tasks": len(rows),
        "draws_per_task": DRAWS,
        "sample_calls": len(rows) * DRAWS,
        "optimizer_updates": 0,
        "draw0_check_passed": True,
        "draw0_all_horizons_check_passed": True,
        "draw0_max_relative_distance_difference": max(
            row["draw0_reference_check"]["max_relative_distance_difference"]
            for row in rows
        ),
        "draw0_expert_rank_changes": sum(
            row["draw0_reference_check"]["changed_expert_rank_count"] for row in rows
        ),
        "draw0_max_relative_distance_difference_by_horizon": {
            str(horizon): max(
                row["draw0_reference_checks_by_horizon"][str(horizon)][
                    "max_relative_distance_difference"
                ]
                for row in rows
            )
            for horizon in HORIZONS
        },
        "draw0_expert_rank_changes_by_horizon": {
            str(horizon): sum(
                row["draw0_reference_checks_by_horizon"][str(horizon)][
                    "changed_expert_rank_count"
                ]
                for row in rows
            )
            for horizon in HORIZONS
        },
        "task_report_sha256": {
            row["task_id"]: sha256_file(output / (row["task_id"] + ".json"))
            for row in rows
        },
        "elapsed_seconds": time.monotonic() - started,
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
    }
    write_json_new(output / "report.json", report)
    return report


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    for name in (
        "config",
        "df-config",
        "assets",
        "tasks",
        "simulator-source",
        "candidates",
        "prepared",
        "checkpoint",
        "encoder-checkpoint",
        "reference-report",
        "output",
    ):
        result.add_argument("--" + name, type=Path, required=True)
    result.add_argument("--run-id", choices=RUNS, required=True)
    result.add_argument("--code-revision", required=True)
    result.add_argument("--expected-gpu-uuid", required=True)
    result.add_argument("--ready-file", type=Path)
    return result


def main() -> None:
    args = parser().parse_args()
    for name in (
        "config",
        "df_config",
        "assets",
        "tasks",
        "simulator_source",
        "candidates",
        "prepared",
        "checkpoint",
        "encoder_checkpoint",
        "reference_report",
        "output",
    ):
        setattr(args, name, getattr(args, name).resolve())
    if args.output.exists():
        raise FileExistsError("Noise-repeat output must be fresh")
    expected_kind, expected_update = _checkpoint_target(args.run_id, args.checkpoint)
    verify_source(args.code_revision)
    tasks_sha256 = sha256_file(args.tasks)
    assets_sha256 = sha256_file(args.assets)
    candidate_index, candidate_record, outcomes, candidate_hashes = (
        load_frozen_candidate_inputs(args.candidates, args.tasks, args.assets)
    )
    horizon_index_path = args.prepared / "index.json"
    horizon_index = json.loads(horizon_index_path.read_text())
    frames_path = args.prepared / horizon_index["frames_file"]
    if (
        horizon_index.get("status") != "completed"
        or horizon_index.get("code_revision") != RANKING002_REVISION
        or horizon_index.get("tasks_sha256") != tasks_sha256
        or horizon_index.get("assets_index_sha256") != assets_sha256
        or horizon_index.get("candidate_index_sha256")
        != candidate_hashes["candidate_index_sha256"]
        or horizon_index.get("candidate_sha256") != candidate_hashes["candidate_sha256"]
        or horizon_index.get("outcomes_sha256") != candidate_hashes["outcomes_sha256"]
        or horizon_index.get("simulator") != PIN
        or horizon_index.get("frames_shape") != [54, 68, 2, 96, 96, 3]
        or horizon_index.get("frames_dtype") != "uint8"
        or horizon_index.get("t_moved_counts") != {"1": 22, "2": 29}
        or horizon_index.get("exact_block5_frame_matches") != 54 * 68
        or horizon_index.get("frames_sha256") != sha256_file(frames_path)
    ):
        raise ValueError("Frozen RANKING-002 prepared frames identity mismatch")
    with np.load(frames_path, allow_pickle=False) as archive:
        horizon_frames = archive["frames"]
    if horizon_frames.shape != (54, 68, 2, 96, 96, 3) or horizon_frames.dtype != np.uint8:
        raise ValueError("Prepared horizon frames have invalid shape or dtype")

    planning_config = PlanningConfig.load(args.config)
    df_config = load_config(args.df_config)
    configure(df_config)
    tasks_record = json.loads(args.tasks.read_text())
    tasks_record["tasks_source_path"] = str(args.tasks)
    with ExitStack() as stack:
        gpu_uuid = require_single_gpu()
        if gpu_uuid != args.expected_gpu_uuid:
            raise ValueError(
                f"Evaluation card mismatch: expected {args.expected_gpu_uuid}, got {gpu_uuid}"
            )
        stack.enter_context(gpu_ownership(gpu_uuid))
        suffix = "df-extension.lock" if expected_update == 200_000 else "df.lock"
        lock = stack.enter_context(
            (args.checkpoint.parent.parent / ("." + args.run_id + "." + suffix)).open("ab")
        )
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dataset, encoder_identity = load_dataset(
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
        model, training_identity = validate_checkpoint_provenance(
            run_id=args.run_id,
            checkpoint=args.checkpoint,
            df_config=df_config,
            assets_sha256=assets_sha256,
        )
        if (
            training_identity["kind"] != expected_kind
            or training_identity["update"] != expected_update
        ):
            raise ValueError("Loaded checkpoint kind/update differs from target")
        if expected_update == 200_000:
            state = training_identity.pop("checkpoint_state")
            verify_identity = training_identity.pop("validate_dataset_identity")
            verify_identity(state["identity"]["dataset"], dataset.identity)
            training_identity["checkpoint_training_identity"] = state["identity"]
        encoder = load_visual_encoder(
            args.encoder_checkpoint, encoder_identity, dataset, device="cuda:0"
        )
        env = simulator_class(args.simulator_source)(resolution=224, relative=True)
        schedule = DiffusionSchedule(
            timesteps=df_config.timesteps, sampling_steps=df_config.sampling_steps
        ).to("cuda:0")
        identity = {
            "run_id": args.run_id,
            "evaluation_code_revision": args.code_revision,
            "training_revision": training_identity["training_revision"],
            "training_identity": training_identity,
            "encoder_identity": encoder_identity,
            "checkpoint_sha256": training_identity["checkpoint_sha256"],
            "checkpoint_path": str(args.checkpoint),
            "reference_report_sha256": sha256_file(args.reference_report),
            "tasks_sha256": tasks_sha256,
            "assets_index_sha256": assets_sha256,
            "candidate_index_sha256": candidate_hashes["candidate_index_sha256"],
            "candidate_sha256": candidate_hashes["candidate_sha256"],
            "horizon_index_sha256": sha256_file(horizon_index_path),
            "horizon_preparation_revision": horizon_index["code_revision"],
            "hdf5_sha256": horizon_index["hdf5_sha256"],
            "simulator_source": horizon_index["simulator_source"],
            "planning_recipe_digest": planning_config.digest(),
            "simulator": PIN,
            "evaluation_gpu_uuid": gpu_uuid,
            "evaluation_gpu_name": torch.cuda.get_device_name(),
            "environment": environment_record(),
            "draws": DRAWS,
            "seed_method": "draw0=keyed_seed(20261130,ranking-sampler,task);draw1-7=keyed_seed(20261130,ranking-sampler-repeat,task,draw)",
            "optimizer_updates": 0,
        }
        if args.ready_file is not None:
            write_json_new(
                args.ready_file,
                {
                    "run_id": args.run_id,
                    "code_revision": args.code_revision,
                    "checkpoint_sha256": training_identity["checkpoint_sha256"],
                    "tasks_sha256": tasks_sha256,
                    "gpu_uuid": gpu_uuid,
                    "pid": os.getpid(),
                    "ready_at": time.time(),
                },
            )
        try:
            with model_time_limit(df_config.max_seconds):
                report = evaluate(
                    run_id=args.run_id,
                    tasks_record=tasks_record,
                    candidate_record=candidate_record,
                    outcomes=outcomes,
                    horizon_frames=horizon_frames,
                    dataset=dataset,
                    model=model,
                    schedule=schedule,
                    encoder=encoder,
                    env=env,
                    output=args.output,
                    device="cuda:0",
                    training_identity=training_identity,
                    encoder_identity=encoder_identity,
                    source_identity={
                        **identity,
                        "evaluation_revision": args.code_revision,
                        "expected_gpu_uuid": args.expected_gpu_uuid,
                    },
                    reference_report=args.reference_report,
                    resource_config=df_config,
                )
            print("NOISE_REPEAT_REPORT", json.dumps(report, sort_keys=True), flush=True)
        except BaseException as error:
            args.output.mkdir(parents=True, exist_ok=True)
            write_json_new(
                args.output / "failure.json",
                {
                    "status": "failed",
                    "run_id": args.run_id,
                    "checkpoint_sha256": training_identity["checkpoint_sha256"],
                    "code_revision": args.code_revision,
                    "exception": type(error).__name__,
                    "message": str(error),
                },
            )
            raise
        finally:
            env.close()


if __name__ == "__main__":
    main()
