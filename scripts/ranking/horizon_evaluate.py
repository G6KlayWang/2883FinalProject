"""Score short- and five-block horizons with one unchanged sampler call per task."""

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
from scripts.encoders.goal_metrics import average_ranks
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
from scripts.ranking.evaluate import _encode_resized, _rank, _spearman
from scripts.ranking.horizon_provenance import (
    load_frozen_candidate_inputs,
    validate_checkpoint_provenance,
    verify_source,
)
from scripts.ranking.prepare import PLANNING_TASK_REVISION
from scripts.ranking.sampling import sample_known_actions

HORIZONS = (1, 2, 5)
TOKEN_FOR_HORIZON = {1: 0, 2: 1, 5: 4}
TOKEN5_RTOL = 1e-5


def _reference_task(
    report_path: Path,
    task: dict,
    candidate_rows: list[dict],
    run_id: str,
    cache: dict,
) -> dict:
    task_id = task["task_id"]
    if task_id in cache:
        return cache[task_id]
    report = json.loads(report_path.read_text())
    if report.get("status") != "completed" or report.get("run_id") != run_id:
        raise ValueError("Archived five-block reference report is incomplete")
    expected_hash = report.get("task_report_sha256", {}).get(task_id)
    if not expected_hash:
        raise ValueError(f"Archived reference has no task: {task_id}")
    task_path = report_path.parent / (task_id + ".json")
    if sha256_file(task_path) != expected_hash:
        raise ValueError(f"Archived task report hash mismatch: {task_id}")
    row = json.loads(task_path.read_text())
    if (
        row.get("task_id") != task_id
        or row.get("run_id") != report.get("run_id")
        or row.get("task_index") != task["task_index"]
        or row.get("episode_id") != task["episode_id"]
        or row.get("family_id") != task["family_id"]
        or row.get("offset") != task["offset"]
        or len(row.get("candidates", [])) != len(candidate_rows)
    ):
        raise ValueError(f"Archived task report identity mismatch: {task_id}")
    for index, (reference_candidate, candidate) in enumerate(
        zip(row["candidates"], candidate_rows)
    ):
        if (
            reference_candidate.get("candidate_index") != index
            or reference_candidate.get("label") != candidate["label"]
            or reference_candidate.get("episode_id") != candidate["episode_id"]
            or reference_candidate.get("offset") != candidate["offset"]
        ):
            raise ValueError(
                f"Archived candidate order/identity mismatch: {task_id}/{index}"
            )
    cache[task_id] = row
    return row


def _token5_check(
    predicted: np.ndarray,
    task_id: str,
    run_id: str,
    task: dict,
    candidate_rows: list[dict],
    report_path: Path,
    cache: dict,
):
    reference = _reference_task(report_path, task, candidate_rows, run_id, cache)
    archived = np.asarray(
        [row["predicted_feature_distance"] for row in reference["candidates"]],
        dtype=np.float64,
    )
    if archived.shape != (68,):
        raise ValueError("Archived five-block reference must contain 68 scores")
    delta = np.abs(predicted - archived)
    relative = delta / np.maximum(np.abs(archived), np.finfo(np.float64).tiny)
    rank_changes = int(
        _rank(predicted[:64], 0) != reference["expert_rank_predicted_recorded64"]
    )
    evidence = {
        "task_id": task_id,
        "max_absolute_distance_difference": float(delta.max()),
        "max_relative_distance_difference": float(relative.max()),
        "changed_expert_rank_count": rank_changes,
        "all_68_within_rtol_1e_5_no_atol": bool(
            np.allclose(predicted, archived, rtol=TOKEN5_RTOL, atol=0.0)
        ),
        "new_expert_rank": _rank(predicted[:64], 0),
        "archived_expert_rank": reference["expert_rank_predicted_recorded64"],
    }
    evidence["passed"] = (
        evidence["all_68_within_rtol_1e_5_no_atol"] and not rank_changes
    )
    return evidence


def _score_horizon(
    candidates,
    predicted,
    true,
    states,
    horizon_goal,
    five_goal_state,
    five_goal_feature,
):
    goal_feature = true[0] if horizon_goal is not None else five_goal_feature
    predicted_distance = (predicted - goal_feature[None]).square().sum(-1).cpu().numpy()
    true_distance = (true - goal_feature[None]).square().sum(-1).cpu().numpy()
    predicted_five = (
        (predicted - five_goal_feature[None]).square().sum(-1).cpu().numpy()
    )
    true_five = (true - five_goal_feature[None]).square().sum(-1).cpu().numpy()
    physical = (
        [state_errors(row.astype(np.float64), horizon_goal) for row in states]
        if horizon_goal is not None
        else []
    )
    five_physical = [
        state_errors(row.astype(np.float64), five_goal_state) for row in states
    ]
    native = (
        np.asarray([row["native_position_distance"] for row in physical])
        if physical
        else np.zeros(68)
    )
    t_position = (
        np.asarray([row["T_position_px"] for row in physical])
        if physical
        else np.zeros(68)
    )
    angle = (
        np.asarray([row["T_angle_rad"] for row in physical])
        if physical
        else np.zeros(68)
    )
    native_five = np.asarray([row["native_position_distance"] for row in five_physical])
    correlations = {}
    for label, count in (("recorded64", 64), ("all68", 68)):
        correlations[label] = {
            "predicted_vs_true_feature": _spearman(
                predicted_distance[:count], true_distance[:count]
            ),
            "predicted_vs_native_position": (
                _spearman(predicted_distance[:count], native[:count])
                if physical
                else None
            ),
            "true_vs_native_position": (
                _spearman(true_distance[:count], native[:count]) if physical else None
            ),
            "predicted_vs_T_position": (
                _spearman(predicted_distance[:count], t_position[:count])
                if physical
                else None
            ),
            "true_vs_T_position": (
                _spearman(true_distance[:count], t_position[:count])
                if physical
                else None
            ),
            "predicted_vs_wrapped_angle": (
                _spearman(predicted_distance[:count], angle[:count])
                if physical
                else None
            ),
            "true_vs_wrapped_angle": (
                _spearman(true_distance[:count], angle[:count]) if physical else None
            ),
        }
    predicted_best, true_best = int(np.argmin(predicted_five[:64])), int(
        np.argmin(true_five[:64])
    )
    native_ranks = average_ranks(native_five[:64]) + 1.0
    rows = []
    for i, candidate in enumerate(candidates):
        rows.append(
            {
                "candidate_index": i,
                "label": candidate["label"],
                "predicted_horizon_feature_distance": float(predicted_distance[i]),
                "true_horizon_feature_distance": float(true_distance[i]),
                "predicted_five_goal_feature_distance": float(predicted_five[i]),
                "true_five_goal_feature_distance": float(true_five[i]),
                "physical_to_horizon_goal": physical[i] if physical else None,
                "physical_to_five_block_goal": five_physical[i],
            }
        )
    special_candidates = {}
    for i, candidate in enumerate(candidates):
        label = candidate["label"]
        if label == "H" or label.startswith("N-"):
            special_candidates[label] = {
                "predicted_distance": float(predicted_distance[i]),
                "true_feature_distance": float(true_distance[i]),
                "farther_than_expert": bool(
                    predicted_distance[i] > predicted_distance[0]
                ),
                "physical_to_horizon_goal": physical[i] if physical else None,
                "physical_to_five_block_goal": five_physical[i],
            }
    return {
        "expert_rank_predicted_recorded64": _rank(predicted_distance[:64], 0),
        "expert_rank_predicted_all68": _rank(predicted_distance, 0),
        "expert_rank_true_feature_recorded64": _rank(true_distance[:64], 0),
        "expert_rank_true_feature_all68": _rank(true_distance, 0),
        "predicted_feature_distances": predicted_distance.tolist(),
        "true_feature_distances": true_distance.tolist(),
        "predicted_five_goal_feature_distances": predicted_five.tolist(),
        "true_five_goal_feature_distances": true_five.tolist(),
        "native_rank_predicted_best_to_five_goal_recorded64": float(
            native_ranks[predicted_best]
        ),
        "native_rank_true_feature_best_to_five_goal_recorded64": float(
            native_ranks[true_best]
        ),
        "predicted_best_candidate_index_to_five_goal": predicted_best,
        "true_feature_best_candidate_index_to_five_goal": true_best,
        "hold_and_noise": special_candidates,
        "correlations": correlations,
        "candidates": rows,
    }


def evaluate(
    *,
    run_id,
    tasks_record,
    candidate_record,
    outcomes,
    horizon_frames,
    dataset,
    model,
    schedule,
    encoder,
    env,
    output,
    device,
    training_identity,
    encoder_identity,
    source_identity,
    reference_report,
    resource_config,
):
    tasks = tasks_record["scopes"]["matched"]
    candidate_tasks = candidate_record["tasks"]
    reference_cache, rows = {}, []
    output.mkdir(parents=True, exist_ok=False)
    history_path = output / "progress.jsonl"
    started = time.monotonic()
    reference_record = json.loads(reference_report.read_text())
    reference_checkpoint = reference_record.get("df_checkpoint_sha256")
    if (
        reference_record.get("run_id") != run_id
        or reference_record.get("status") != "completed"
        or reference_checkpoint != training_identity["checkpoint_sha256"]
        or reference_record.get("tasks") != 54
        or reference_record.get("candidate_sha256")
        != source_identity["candidate_sha256"]
        or reference_record.get("candidate_index_sha256")
        != source_identity["candidate_index_sha256"]
        or reference_record.get("tasks_sha256") != source_identity["tasks_sha256"]
        or reference_record.get("assets_index_sha256")
        != source_identity["assets_index_sha256"]
        or reference_record.get("sample_calls") != 54
    ):
        raise ValueError(
            "Five-block reference report is not bound to this run/checkpoint/inputs"
        )
    for task_index, (task, candidate_task) in enumerate(zip(tasks, candidate_tasks)):
        check_resources(output, controls(resource_config))
        if (
            candidate_task["task_id"] != task["task_id"]
            or candidate_task["task_index"] != task["task_index"]
        ):
            raise ValueError("Candidate task order/identity mismatch")
        initial, actions = episode_data(dataset.prepared, task["episode_id"])
        frames, blocks = reset_prefix(env, initial, actions, task["offset"])
        if not np.array_equal(env._get_obs(), np.asarray(task["start_state"])):
            raise ValueError(f"Prefix start state mismatch: {task['task_id']}")
        context_begin = max(0, len(frames) - 5)
        observed = encode_images(encoder, frames[context_begin:], device=device)
        context = context_tokens(observed, blocks[context_begin:], dataset.normalizer)
        actions_raw = np.asarray(
            [row["actions"] for row in candidate_task["candidates"]], dtype=np.float64
        )
        normalized = dataset.normalizer.apply(actions_raw.reshape(-1, 2)).reshape(
            68, 5, 10
        )
        action_tensor = torch.from_numpy(normalized).to(device)
        generator = torch.Generator(device="cpu").manual_seed(
            keyed_seed(SEED, "ranking-sampler", task["task_index"])
        )
        sampled = sample_known_actions(
            model,
            schedule,
            context,
            action_tensor,
            generator=generator,
            stabilization_level=10,
        )
        predicted = {h: sampled[:, TOKEN_FOR_HORIZON[h], 10:] for h in HORIZONS}
        true = {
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
        states = outcomes["states"][task_index]
        horizons = {}
        token5_check = None
        for horizon in HORIZONS:
            horizon_goal = (
                states[0, horizon].astype(np.float64) if horizon < 5 else None
            )
            metric = _score_horizon(
                candidate_task["candidates"],
                predicted[horizon],
                true[horizon],
                states[:, horizon],
                horizon_goal,
                np.asarray(task["goal_state"], dtype=np.float64),
                frozen_goal,
            )
            numeric_scores = (
                metric["predicted_feature_distances"],
                metric["true_feature_distances"],
                metric["predicted_five_goal_feature_distances"],
                metric["true_five_goal_feature_distances"],
            )
            if not all(np.isfinite(values).all() for values in numeric_scores):
                raise FloatingPointError(
                    f"Nonfinite short-horizon score: {task['task_id']} horizon {horizon}"
                )
            metric["goal_feature_source"] = (
                "frozen five-block task goal"
                if horizon == 5
                else "expert candidate frame at this horizon"
            )
            metric["expert_predicted_goal_distance"] = float(
                (
                    predicted[horizon][0]
                    - (frozen_goal if horizon == 5 else true[horizon][0])
                )
                .square()
                .sum()
                .item()
            )
            horizons[str(horizon)] = metric
            if horizon == 5:
                five_distances = (
                    (predicted[5] - frozen_goal[None]).square().sum(-1).cpu().numpy()
                )
                token5_check = _token5_check(
                    five_distances,
                    task["task_id"],
                    run_id,
                    task,
                    candidate_task["candidates"],
                    reference_report,
                    reference_cache,
                )
        row = {
            "run_id": run_id,
            "task_id": task["task_id"],
            "task_index": task["task_index"],
            "episode_id": task["episode_id"],
            "family_id": task["family_id"],
            "offset": task["offset"],
            "context_tokens": len(context),
            "token5_reproduction": token5_check,
            "horizons": horizons,
        }
        task_path = output / (task["task_id"] + ".json")
        if not token5_check["passed"]:
            write_json_new(task_path, row)
            raise ValueError("Token-5 reproduction failed: " + json.dumps(token5_check))
        write_json_new(task_path, row)
        rows.append(row)
        with history_path.open("a" if history_path.exists() else "x") as stream:
            stream.write(json.dumps({"task_id": task["task_id"], "done": True}) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        print("HORIZON_TASK_DONE", run_id, task["task_id"], flush=True)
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
        "tasks_sha256": source_identity["tasks_sha256"],
        "assets_index_sha256": source_identity["assets_index_sha256"],
        "candidate_index_sha256": source_identity["candidate_index_sha256"],
        "candidate_sha256": source_identity["candidate_sha256"],
        "horizon_index_sha256": source_identity["horizon_index_sha256"],
        "hdf5_sha256": source_identity["hdf5_sha256"],
        "simulator_source": source_identity["simulator_source"],
        "simulator": PIN,
        "evaluation_gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "expected_evaluation_gpu_uuid": source_identity["expected_gpu_uuid"],
        "evaluation_gpu_name": (
            torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
        ),
        "environment": environment_record(),
        "tasks": len(rows),
        "sample_calls": len(rows),
        "optimizer_updates": 0,
        "token5_check_passed": True,
        "token5_max_relative_distance_difference": max(
            row["token5_reproduction"]["max_relative_distance_difference"]
            for row in rows
        ),
        "token5_expert_rank_changes": sum(
            row["token5_reproduction"]["changed_expert_rank_count"] for row in rows
        ),
        "task_report_sha256": {
            row["task_id"]: sha256_file(output / (row["task_id"] + ".json"))
            for row in rows
        },
        "elapsed_seconds": time.monotonic() - started,
        "peak_gpu_memory_bytes": (
            torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        ),
    }
    write_json_new(output / "report.json", report)
    return report


def parser():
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
    result.add_argument("--run-id", choices=RUN_IDS, required=True)
    result.add_argument("--code-revision", required=True)
    result.add_argument("--expected-gpu-uuid", required=True)
    result.add_argument("--ready-file", type=Path)
    return result


def main():
    args = parser().parse_args()
    for name in (
        "config",
        "df_config",
        "assets",
        "tasks",
        "candidates",
        "prepared",
        "checkpoint",
        "encoder_checkpoint",
        "reference_report",
        "output",
    ):
        setattr(args, name, getattr(args, name).resolve())
    verify_source(args.code_revision)
    if args.output.exists():
        raise FileExistsError("Horizon output must be fresh")
    tasks_sha256, assets_sha256 = sha256_file(args.tasks), sha256_file(args.assets)
    candidate_index, candidate_record, outcomes, candidate_hashes = (
        load_frozen_candidate_inputs(args.candidates, args.tasks, args.assets)
    )
    horizon_index = json.loads((args.prepared / "index.json").read_text())
    frames_path = args.prepared / horizon_index["frames_file"]
    if (
        horizon_index.get("status") != "completed"
        or horizon_index.get("code_revision") != args.code_revision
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
        raise ValueError("Prepared short-horizon frame identity mismatch")
    with np.load(frames_path, allow_pickle=False) as archive:
        horizon_frames = archive["frames"]
    if (
        horizon_frames.shape != (54, 68, 2, 96, 96, 3)
        or horizon_frames.dtype != np.uint8
    ):
        raise ValueError("Prepared horizon frames have an invalid shape or dtype")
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
        lock_suffix = (
            "df-extension.lock"
            if args.checkpoint.name == "step-200000.pt"
            else "df.lock"
        )
        lock = stack.enter_context(
            (
                args.checkpoint.parent.parent / ("." + args.run_id + "." + lock_suffix)
            ).open("ab")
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
        if args.checkpoint.name == "step-200000.pt":
            state = training_identity.pop("checkpoint_state")
            identity_check = training_identity.pop("validate_dataset_identity")
            identity_check(state["identity"]["dataset"], dataset.identity)
            training_identity["checkpoint_training_identity"] = state["identity"]
        encoder = load_visual_encoder(
            args.encoder_checkpoint, encoder_identity, dataset, device="cuda:0"
        )
        schedule = DiffusionSchedule(
            timesteps=df_config.timesteps, sampling_steps=df_config.sampling_steps
        ).to("cuda:0")
        env = simulator_class(args.simulator_source)(resolution=224, relative=True)
        stack.enter_context(model_time_limit(df_config.max_seconds))
        if args.ready_file:
            write_json_new(
                args.ready_file,
                {
                    "run_id": args.run_id,
                    "code_revision": args.code_revision,
                    "checkpoint_sha256": training_identity["checkpoint_sha256"],
                    "gpu_uuid": gpu_uuid,
                    "pid": os.getpid(),
                    "ready_at": time.time(),
                },
            )
        try:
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
                    "evaluation_revision": args.code_revision,
                    "expected_gpu_uuid": args.expected_gpu_uuid,
                    "checkpoint_path": str(args.checkpoint),
                    "tasks_sha256": tasks_sha256,
                    "assets_index_sha256": assets_sha256,
                    "candidate_index_sha256": candidate_hashes[
                        "candidate_index_sha256"
                    ],
                    "candidate_sha256": candidate_hashes["candidate_sha256"],
                    "hdf5_sha256": horizon_index["hdf5_sha256"],
                    "simulator_source": horizon_index["simulator_source"],
                    "horizon_index_sha256": sha256_file(args.prepared / "index.json"),
                },
                reference_report=args.reference_report,
                resource_config=df_config,
            )
            print(
                "SHORT_HORIZON_REPORT", json.dumps(report, sort_keys=True), flush=True
            )
        except BaseException as error:
            args.output.mkdir(parents=True, exist_ok=True)
            write_json_new(
                args.output / "failure.json",
                {
                    "status": "failed",
                    "run_id": args.run_id,
                    "checkpoint": str(args.checkpoint),
                    "code_revision": args.code_revision,
                    "exception": type(error).__name__,
                    "message": str(error),
                    "reference_report_sha256": sha256_file(args.reference_report),
                },
            )
            raise
        finally:
            env.close()


if __name__ == "__main__":
    main()
