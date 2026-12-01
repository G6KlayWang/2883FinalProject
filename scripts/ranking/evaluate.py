"""One-model, validation-only ranking diagnostic over frozen candidates."""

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
from scripts.encoders.goal_metrics import average_ranks
from scripts.encoders.environment import environment_record
from scripts.encoders.rng import keyed_seed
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
from scripts.planning.planner import context_tokens
from scripts.planning.simulator import PIN, reset_prefix, simulator_class, state_errors
from scripts.planning.tasks import episode_data
from scripts.planning.validation import goal_image_path, validate_tasks
from scripts.ranking.candidates import SEED
from scripts.ranking.prepare import PLANNING_TASK_REVISION
from scripts.ranking.sampling import sample_known_actions


def _spearman(first: np.ndarray, second: np.ndarray) -> float | None:
    if len(first) < 2:
        return None
    a, b = average_ranks(first), average_ranks(second)
    a, b = a - a.mean(), b - b.mean()
    denominator = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    return float(np.sum(a * b) / denominator) if denominator else None


def _rank(values: np.ndarray, index: int) -> float:
    return float(average_ranks(values)[index] + 1.0)


def _encode_resized(encoder, images: np.ndarray, *, device: str) -> torch.Tensor:
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[1:] != (96, 96, 3):
        raise ValueError("Frozen candidate images must have uint8 shape (N,96,96,3)")
    batch = np.stack(
        [
            np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32)
            / np.float32(255)
            for image in images
        ]
    )
    result = encoder(torch.from_numpy(batch).to(device))
    if result.shape != (len(images), 128) or not torch.isfinite(result).all():
        raise FloatingPointError("Invalid effective features for candidate frames")
    return result


def _task_metrics(
    run_id: str,
    task: dict,
    candidate_task: dict,
    predicted_distance: np.ndarray,
    true_distance: np.ndarray,
    states: np.ndarray,
    *,
    context_length: int,
) -> dict:
    candidates = candidate_task["candidates"]
    if (
        len(candidates) != 68
        or predicted_distance.shape != (68,)
        or true_distance.shape != (68,)
    ):
        raise ValueError("Candidate score population must contain exactly 68 items")
    goal = np.asarray(task["goal_state"], dtype=np.float64)
    physical = [state_errors(state.astype(np.float64), goal) for state in states[:, -1]]
    position = np.asarray([row["native_position_distance"] for row in physical])
    angle = np.asarray([row["T_angle_rad"] for row in physical])
    expert_rank_predicted = _rank(predicted_distance[:64], 0)
    expert_rank_true = _rank(true_distance[:64], 0)
    correlations = {}
    for name, count in (("recorded64", 64), ("all68", 68)):
        correlations[name] = {
            "predicted_vs_true_feature": _spearman(
                predicted_distance[:count], true_distance[:count]
            ),
            "true_feature_vs_native_position": _spearman(
                true_distance[:count], position[:count]
            ),
            "true_feature_vs_wrapped_angle": _spearman(
                true_distance[:count], angle[:count]
            ),
            "predicted_feature_vs_native_position": _spearman(
                predicted_distance[:count], position[:count]
            ),
            "predicted_feature_vs_wrapped_angle": _spearman(
                predicted_distance[:count], angle[:count]
            ),
        }

    noise_and_hold = {}
    for index in (64, 65, 66, 67):
        candidate = candidates[index]
        comparison = np.concatenate(
            (predicted_distance[1:64], [predicted_distance[index]])
        )
        noise_and_hold[candidate["label"]] = {
            "rank_among_63_distractors_and_self": _rank(comparison, 63),
            "predicted_distance_exceeds_expert": bool(
                predicted_distance[index] > predicted_distance[0]
            ),
            "predicted_distance": float(predicted_distance[index]),
            "true_feature_distance": float(true_distance[index]),
            "physical": physical[index],
            "outside_train_components": candidate["outside_train_components"],
            "proposed_outside_train_components": candidate["outside_train_components"],
            "clipped_components": candidate["clipped_components"],
        }

    rows = []
    for index, candidate in enumerate(candidates):
        rows.append(
            {
                "candidate_index": index,
                "label": candidate["label"],
                "episode_id": candidate["episode_id"],
                "offset": candidate["offset"],
                "predicted_feature_distance": float(predicted_distance[index]),
                "true_feature_distance": float(true_distance[index]),
                "physical": physical[index],
                "states_at_block_boundaries": states[index].tolist(),
                "outside_train_components": candidate["outside_train_components"],
                "clipped_components": candidate["clipped_components"],
            }
        )
    distractor_success = sum(row["native_success"] for row in physical[1:64])
    return {
        "run_id": run_id,
        "task_id": task["task_id"],
        "task_index": task["task_index"],
        "episode_id": task["episode_id"],
        "family_id": task["family_id"],
        "offset": task["offset"],
        "context_tokens": context_length,
        "expert_rank_predicted_recorded64": expert_rank_predicted,
        "expert_rank_true_feature_recorded64": expert_rank_true,
        "correlations": correlations,
        "noise_and_hold": noise_and_hold,
        "distractor_success_count": distractor_success,
        "candidates": rows,
    }


def _rank_summary(rows: list[dict]) -> dict:
    ranks = np.asarray(
        [row["expert_rank_predicted_recorded64"] for row in rows], dtype=np.float64
    )
    return {
        "count": int(len(ranks)),
        "median": float(np.median(ranks)),
        "q25": float(np.quantile(ranks, 0.25)),
        "q75": float(np.quantile(ranks, 0.75)),
        "rank1_count": int(np.count_nonzero(ranks == 1.0)),
        "rank_le_6_4_count": int(np.count_nonzero(ranks <= 6.4)),
    }


def evaluate_run(
    *,
    run_id: str,
    tasks_record: dict,
    tasks_sha256: str,
    candidate_record: dict,
    outcomes: dict,
    index: dict,
    dataset,
    model,
    schedule,
    encoder,
    env,
    output: Path,
    device: str,
    training_identity: dict,
    dataset_run_identity: dict,
    resource_config,
) -> dict:
    matched = tasks_record["scopes"]["matched"]
    candidate_tasks = candidate_record["tasks"]
    states, images = outcomes["states"], outcomes["terminal_images"]
    if states.shape != (54, 68, 6, 7) or images.shape != (54, 68, 96, 96, 3):
        raise ValueError("Candidate outcome arrays differ from frozen shapes")
    if len(candidate_tasks) != len(matched):
        raise ValueError("Candidate manifest does not cover all matched tasks")

    output.mkdir(parents=True, exist_ok=False)
    task_rows = []
    episode_states = {}
    history_path = output / "progress.jsonl"
    started = time.monotonic()
    for task_index, (task, candidate_task) in enumerate(zip(matched, candidate_tasks)):
        check_resources(output, controls(resource_config))
        if (
            candidate_task["task_id"] != task["task_id"]
            or candidate_task["task_index"] != task["task_index"]
            or candidate_task["expert_episode_id"] != task["episode_id"]
        ):
            raise ValueError("Candidate task order/identity differs from frozen tasks")
        initial, recorded_actions = episode_data(dataset.prepared, task["episode_id"])
        frames, blocks = reset_prefix(env, initial, recorded_actions, task["offset"])
        if not np.array_equal(env._get_obs(), np.asarray(task["start_state"])):
            raise ValueError(f"Prefix start state differs for {task['task_id']}")
        history_start = max(0, len(frames) - 5)
        observed_features = encode_images(
            encoder, frames[history_start:], device=device
        )
        context = context_tokens(
            observed_features,
            blocks[history_start:],
            dataset.normalizer,
        )
        with Image.open(goal_image_path(index["tasks_directory"], task)) as image:
            goal_image = np.asarray(image.convert("RGB"))
        goal_feature = encode_images(encoder, [goal_image], device=device)[0]
        raw_actions = np.asarray(
            [row["actions"] for row in candidate_task["candidates"]],
            dtype=np.float64,
        )
        normalized = dataset.normalizer.apply(raw_actions.reshape(-1, 2)).reshape(
            68, 5, 10
        )
        action_tensor = torch.from_numpy(normalized).to(device)
        generator = torch.Generator(device="cpu").manual_seed(
            keyed_seed(SEED, "ranking-sampler", task["task_index"])
        )
        predicted = sample_known_actions(
            model,
            schedule,
            context,
            action_tensor,
            generator=generator,
            stabilization_level=10,
        )
        predicted_features = predicted[:, -1, 10:]
        predicted_distance = (
            (predicted_features - goal_feature[None]).square().sum(-1).cpu().numpy()
        )
        true_features = _encode_resized(encoder, images[task_index], device=device)
        true_distance = (
            (true_features - goal_feature[None]).square().sum(-1).cpu().numpy()
        )
        if (
            not np.isfinite(predicted_distance).all()
            or not np.isfinite(true_distance).all()
        ):
            raise FloatingPointError(f"Nonfinite ranking scores for {task['task_id']}")
        row = _task_metrics(
            run_id,
            task,
            candidate_task,
            predicted_distance,
            true_distance,
            states[task_index],
            context_length=len(context),
        )
        path = output / (task["task_id"] + ".json")
        write_json_new(path, row)
        task_rows.append(row)
        episode_states[task["task_id"]] = {
            "start_state_matches": True,
            "expert_exact_goal_replay": bool(
                np.array_equal(
                    states[task_index, 0, -1],
                    np.asarray(task["goal_state"], dtype=np.float32),
                )
            ),
        }
        with history_path.open("a" if history_path.exists() else "x") as history:
            history.write(json.dumps({"task_id": task["task_id"], "done": True}) + "\n")
            history.flush()
            os.fsync(history.fileno())
        print("RANKING_TASK_DONE", run_id, task["task_id"], flush=True)

    if (
        sum(record["expert_exact_goal_replay"] for record in episode_states.values())
        != 54
    ):
        raise ValueError(
            "Frozen candidate positive controls must pass for all 54 tasks"
        )
    if not all(
        np.isfinite(row["expert_rank_predicted_recorded64"])
        and np.isfinite(row["expert_rank_true_feature_recorded64"])
        for row in task_rows
    ):
        raise FloatingPointError("Nonfinite expert ranks")
    report = {
        "status": "completed",
        "run_id": run_id,
        "code_revision": index["code_revision"],
        "tasks_source_path": index["tasks_source_path"],
        "tasks_sha256": tasks_sha256,
        "planning_task_revision": PLANNING_TASK_REVISION,
        "assets_index_sha256": index["assets_index_sha256"],
        "planning_recipe_digest": index["planning_recipe_digest"],
        "df_recipe_digest": training_identity["training_identity"]["recipe"],
        "candidate_sha256": index["candidate_sha256"],
        "candidate_index_sha256": index["candidate_index_sha256"],
        "outcomes_sha256": index["outcomes_sha256"],
        "simulator": PIN,
        "training": training_identity,
        "df_checkpoint_sha256": training_identity["checkpoint_sha256"],
        "df_checkpoint_path": str(index["df_checkpoint_path"]),
        "encoder": dataset_run_identity,
        "encoder_checkpoint_path": str(index["encoder_checkpoint_path"]),
        "evaluation_gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "evaluation_gpu_name": (
            torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
        ),
        "environment": environment_record(),
        "runtime_controls": {
            "torch_intraop_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        },
        "tasks": len(task_rows),
        "sample_calls": len(task_rows),
        "candidate_sequences_scored": 68 * len(task_rows),
        "optimizer_updates": 0,
        "start_state_matches": True,
        "exact_start_state_matches": len(task_rows),
        "expert_exact_goal_replays": sum(
            record["expert_exact_goal_replay"] for record in episode_states.values()
        ),
        "all_scores_finite": True,
        "expert_rank_summary": _rank_summary(task_rows),
        "context_length_summary": {
            "1": _rank_summary(
                [row for row in task_rows if row["context_tokens"] == 1]
            ),
            "2-4": _rank_summary(
                [row for row in task_rows if 2 <= row["context_tokens"] <= 4]
            ),
            "5": _rank_summary(
                [row for row in task_rows if row["context_tokens"] == 5]
            ),
        },
        "task_report_sha256": {
            row["task_id"]: sha256_file(output / (row["task_id"] + ".json"))
            for row in task_rows
        },
        "elapsed_seconds": time.monotonic() - started,
        "peak_gpu_memory_bytes": (
            torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        ),
    }
    write_json_new(output / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "config",
        "df-config",
        "assets",
        "tasks",
        "simulator-source",
        "candidates",
        "checkpoint",
        "encoder-checkpoint",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--run-id", choices=RUN_IDS, required=True)
    parser.add_argument("--code-revision", required=True)
    parser.add_argument("--ready-file", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Ranking output must be fresh; preserve partial evidence")
    verify_evaluation_source(args.code_revision)
    config = PlanningConfig.load(args.config)
    df_config = load_config(args.df_config)
    configure(df_config)
    index = json.loads((args.candidates / "index.json").read_text())
    candidate_path = args.candidates / "candidates.json"
    outcomes_path = args.candidates / index["outcomes_file"]
    if (
        index.get("status") != "completed"
        or index.get("code_revision") != args.code_revision
        or index.get("candidate_sha256") != sha256_file(candidate_path)
        or index.get("outcomes_sha256") != sha256_file(outcomes_path)
        or index.get("simulator") != PIN
    ):
        raise ValueError("Frozen candidate manifest/outcomes identity mismatch")
    candidate_record = json.loads(candidate_path.read_text())
    outcomes = np.load(outcomes_path, allow_pickle=False)
    tasks_sha256, assets_sha256 = sha256_file(args.tasks), sha256_file(args.assets)
    tasks_record = json.loads(args.tasks.read_text())
    if (
        index["tasks_sha256"] != tasks_sha256
        or index["assets_index_sha256"] != assets_sha256
        or Path(index["tasks_source_path"]).resolve() != args.tasks.resolve()
    ):
        raise ValueError("Candidate set belongs to different tasks/assets paths")
    tasks_record["tasks_source_path"] = str(args.tasks.resolve())

    with ExitStack() as stack:
        gpu_uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        stack.enter_context(gpu_ownership(gpu_uuid))
        require_single_gpu()
        lock = stack.enter_context(
            (args.checkpoint.parent.parent / ("." + args.run_id + ".df.lock")).open(
                "ab"
            )
        )
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dataset, dataset_run_identity = load_dataset(
            args.assets, args.run_id, "validation", horizon=9
        )
        validate_tasks(
            tasks_record,
            dataset.prepared,
            config,
            assets_sha256=assets_sha256,
            revision=PLANNING_TASK_REVISION,
            normalizer=dataset.normalizer,
        )
        if args.checkpoint.name != "step-050000.pt":
            raise ValueError("Ranking requires each model's final50000 checkpoint")
        model, training = load_final_model(
            args.checkpoint,
            df_config,
            run_id=args.run_id,
            assets_sha256=assets_sha256,
            device="cuda:0",
        )
        encoder = load_visual_encoder(
            args.encoder_checkpoint, dataset_run_identity, dataset, device="cuda:0"
        )
        schedule = DiffusionSchedule().to("cuda:0")
        env = simulator_class(args.simulator_source)(resolution=224, relative=True)
        stack.enter_context(model_time_limit(df_config.max_seconds))
        if args.ready_file is not None:
            write_json_new(
                args.ready_file,
                {
                    "run_id": args.run_id,
                    "code_revision": args.code_revision,
                    "tasks_sha256": tasks_sha256,
                    "candidate_sha256": index["candidate_sha256"],
                    "gpu_uuid": gpu_uuid,
                    "pid": os.getpid(),
                    "ready_at": time.time(),
                },
            )
        try:
            report = evaluate_run(
                run_id=args.run_id,
                tasks_record=tasks_record,
                tasks_sha256=tasks_sha256,
                candidate_record=candidate_record,
                outcomes=outcomes,
                index={
                    **index,
                    "tasks_directory": args.tasks.parent,
                    "df_checkpoint_path": args.checkpoint.resolve(),
                    "encoder_checkpoint_path": args.encoder_checkpoint.resolve(),
                    "candidate_index_sha256": sha256_file(
                        args.candidates / "index.json"
                    ),
                    "planning_recipe_digest": config.digest(),
                },
                dataset=dataset,
                model=model,
                schedule=schedule,
                encoder=encoder,
                env=env,
                output=args.output,
                device="cuda:0",
                training_identity=training,
                dataset_run_identity=dataset_run_identity,
                resource_config=df_config,
            )
            print("RANKING_REPORT", json.dumps(report, sort_keys=True), flush=True)
        except BaseException as error:
            args.output.mkdir(parents=True, exist_ok=True)
            write_json_new(
                args.output / "failure.json",
                {
                    "status": "failed",
                    "run_id": args.run_id,
                    "exception": type(error).__name__,
                    "message": str(error),
                    "tasks_sha256": tasks_sha256,
                    "candidate_sha256": index["candidate_sha256"],
                },
            )
            raise
        finally:
            env.close()


if __name__ == "__main__":
    main()
