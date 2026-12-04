"""Evaluate one final LEWM checkpoint with fixed PushT prediction/ranking inputs."""

from pathlib import Path
import argparse
import json
import os
import subprocess
import time

import numpy as np
import torch
from PIL import Image

from scripts.data.file_io import sha256_file, write_json_new
from scripts.df.artifacts import load_dataset as load_abc_dataset
from scripts.df.new_encoders.assets import load_dataset as load_deg_dataset
from scripts.df.runtime import gpu_ownership
from scripts.encoders.environment import environment_record
from scripts.encoders.probes import load_probe
from scripts.encoders.runtime import require_single_gpu
from scripts.lewm.config import (
    ACTION_NORMALIZER_DIGEST,
    RECIPE,
    RUN_IDS,
    recipe_digest,
)
from scripts.lewm.evaluation_provenance import (
    TRAINING_REVISION,
    validate_final_training_artifacts,
    validate_validation_dataset_identity,
    verify_evaluation_source,
)
from scripts.lewm.model import Predictor
from scripts.lewm.rollout import sliding_rollout
from scripts.planning.artifacts import encode_images, load_visual_encoder
from scripts.planning.baseline import pose_scores
from scripts.planning.config import PlanningConfig
from scripts.planning.simulator import PIN, reset_prefix, simulator_class
from scripts.planning.tasks import episode_data
from scripts.planning.validation import goal_image_path, validate_tasks
from scripts.ranking.candidates import SEED
from scripts.ranking.evaluate import _encode_resized
from scripts.ranking.horizon_evaluate import HORIZONS as RANKING_HORIZONS
from scripts.ranking.horizon_evaluate import _rank, _score_horizon
from scripts.ranking.horizon_provenance import load_frozen_candidate_inputs
from scripts.ranking.prepare import PLANNING_TASK_REVISION


PREDICTION_HORIZONS = (1, 2, 4, 8)
PREDICTION_OUTPUT_INDEX = {1: 0, 2: 1, 4: 3, 8: 7}
PREDICTION_STATE_FRAME_SLOT = {1: 2, 2: 3, 4: 5, 8: 9}
EXPECTED_KNOWN_ACTION_WINDOWS = 13_534
RANKING_OUTPUT_INDEX = {1: 0, 2: 1, 5: 4}
RANKING_BASE_REVISION = "30be128684ba743bcf84d1fa14628512143caf73"
RANKING_INPUT_HASHES = {
    "tasks": "a146cfae5bb6b0e63efc1486b3077156fb7d04add5412f192ca53279aa6587ae",
    "df001_assets": "c9e558bc8954905cf6b20c955835150b62bcc1429e1816d72ccec78b1d7a883b",
    "candidate_index": "d8c1b9b955ba61721f7964c13235b776c75937653fcde195cb525c05ba7c5ced",
    "candidates": "bfeef30dce3cb9a6406d550c6428fa44a5a63dc5f70bf97c755eacba3ff45837",
    "outcomes": "6118c69559d0e8b4219444555b622399c603c987f9769e8f9373f134a1e49b8f",
    "prepared_index": "9723816cc138b7d2709a172cde974c35869220910fcaf7d4eaca230598abb625",
    "prepared_frames": "b74704a7c4e1a7a98b96ab65faec88dda6b3bc84a73bb0c491955ab7ee13047b",
}


def known_action_inputs(e0: torch.Tensor, tokens: torch.Tensor):
    """Build the two-real-frame context and eight known outgoing actions."""
    if e0.ndim != 2 or e0.shape[1] != 128 or tokens.shape != (len(e0), 9, 138):
        raise ValueError("LEWM evaluation expects e0=(B,128), W10 tokens=(B,9,138)")
    initial = torch.stack((e0, tokens[:, 0, 10:]), dim=1)
    observed_actions = tokens[:, :1, :10]
    future_actions = tokens[:, 1:, :10]
    truth = tokens[:, [1, 2, 4, 8], 10:]
    return initial, observed_actions, future_actions, truth


def distractor_pick(distances: np.ndarray) -> tuple[int, float]:
    """Pick among candidates 1..63 and return the 64-sequence expert rank."""
    values = np.asarray(distances, dtype=np.float64)
    if values.shape != (68,) or not np.isfinite(values).all():
        raise ValueError("Ranking requires 68 finite candidate distances")
    return int(np.argmin(values[1:64]) + 1), _rank(values[:64], 0)


def _load_run_dataset(assets_path: Path, run_id: str):
    assets = json.loads(assets_path.read_text())
    if isinstance(assets.get("runs"), list):
        dataset, run = load_abc_dataset(
            assets_path, run_id, "validation", horizon=9
        )
    elif isinstance(assets.get("runs"), dict):
        dataset, run = load_deg_dataset(
            assets_path, run_id, "validation", horizon=9
        )
    else:
        raise ValueError("Unrecognized frozen encoder assets schema")
    if dataset.split != "validation" or dataset.horizon != 9 or dataset.stride != 1:
        raise ValueError("LEWM evaluation requires all fixed W10 validation windows")
    if len(dataset) != EXPECTED_KNOWN_ACTION_WINDOWS:
        raise ValueError("LEWM known-action validation window count changed")
    return dataset, run


def _load_final_predictor(state: dict, *, device: str):
    torch.set_default_dtype(torch.float32)
    model = Predictor().to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval().requires_grad_(False)
    if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise ValueError("LEWM evaluation requires FP32 model parameters")
    return model


def _target_states(dataset, samples: list[dict]) -> dict[int, np.ndarray]:
    states = {horizon: [] for horizon in PREDICTION_HORIZONS}
    episodes = dataset.prepared.manifest["episodes"]
    with dataset.prepared._open() as handle:
        for sample in samples:
            metadata = sample["metadata"]
            episode = episodes[metadata["episode_id"]]
            for horizon in PREDICTION_HORIZONS:
                frame = metadata["frame_indices"][PREDICTION_STATE_FRAME_SLOT[horizon]]
                states[horizon].append(
                    np.asarray(handle["state"][episode["offset"] + frame])
                )
    return {horizon: np.stack(rows) for horizon, rows in states.items()}


@torch.inference_mode()
def evaluate_known_actions(
    model,
    dataset,
    probe,
    *,
    device: str,
    batch_size: int = 128,
) -> dict:
    """Run one deterministic pass over every W10 validation window."""
    if model.training:
        raise ValueError("Known-action evaluation requires model.eval()")
    if dataset.split != "validation" or dataset.horizon != 9 or batch_size < 1:
        raise ValueError("Known-action evaluation requires fixed validation windows")
    predictions = {horizon: [] for horizon in PREDICTION_HORIZONS}
    truths = {horizon: [] for horizon in PREDICTION_HORIZONS}
    copies = {horizon: [] for horizon in PREDICTION_HORIZONS}
    state_rows = {horizon: [] for horizon in PREDICTION_HORIZONS}
    for start in range(0, len(dataset), batch_size):
        samples = [dataset[index] for index in range(start, min(start + batch_size, len(dataset)))]
        e0 = torch.from_numpy(np.stack([sample["e0"] for sample in samples])).to(device)
        tokens = torch.from_numpy(np.stack([sample["tokens"] for sample in samples])).to(device)
        initial, observed, future, truth = known_action_inputs(e0, tokens)
        predicted = sliding_rollout(model, initial, observed, future)
        states = _target_states(dataset, samples)
        for horizon in PREDICTION_HORIZONS:
            predictions[horizon].append(
                predicted[:, PREDICTION_OUTPUT_INDEX[horizon]].cpu().numpy()
            )
            truths[horizon].append(truth[:, PREDICTION_HORIZONS.index(horizon)].cpu().numpy())
            copies[horizon].append(tokens[:, 0, 10:].cpu().numpy())
            state_rows[horizon].append(states[horizon])
    report = {
        "windows": len(dataset),
        "split": "validation",
        "dataset_identity": dataset.identity,
        "context": {
            "real_feature_frames": [0, 1],
            "observed_action_blocks": [0],
            "future_actions": [1, 2, 3, 4, 5, 6, 7, 8],
            "max_history": 3,
            "future_features_read": False,
        },
        "horizons": {},
        "copy_last_reference": {"horizons": {}},
    }
    for horizon in PREDICTION_HORIZONS:
        predicted = np.concatenate(predictions[horizon])
        truth = np.concatenate(truths[horizon])
        copied = np.concatenate(copies[horizon])
        labels = np.concatenate(state_rows[horizon])
        if not all(np.isfinite(value).all() for value in (predicted, truth, copied, labels)):
            raise FloatingPointError(f"Nonfinite known-action evaluation at horizon {horizon}")
        report["horizons"][str(horizon)] = {
            "feature_mse": float(np.mean((predicted.astype(np.float64) - truth) ** 2)),
            "copy_last_feature_mse": float(np.mean((copied.astype(np.float64) - truth) ** 2)),
            "pose_probe": pose_scores(predicted, labels, probe),
            "copy_last_pose": pose_scores(copied, labels, probe),
            "true_feature_probe_baseline": pose_scores(truth, labels, probe),
        }
        report["copy_last_reference"]["horizons"][str(horizon)] = {
            "feature_mse": float(np.mean((copied.astype(np.float64) - truth) ** 2)),
            "pose_probe": pose_scores(copied, labels, probe),
            "true_feature_probe_baseline": pose_scores(truth, labels, probe),
        }
    return report


def validate_prepared_ranking(
    *,
    prepared_root: Path,
    tasks_sha256: str,
    df001_assets_sha256: str,
    candidate_hashes: dict,
) -> tuple[dict, np.ndarray, str]:
    index_path = prepared_root / "index.json"
    index = json.loads(index_path.read_text())
    frames_path = prepared_root / index["frames_file"]
    if (
        sha256_file(index_path) != RANKING_INPUT_HASHES["prepared_index"]
        or index.get("frames_sha256") != RANKING_INPUT_HASHES["prepared_frames"]
        or index.get("status") != "completed"
        or index.get("code_revision") != RANKING_BASE_REVISION
        or index.get("planning_task_revision") != PLANNING_TASK_REVISION
        or index.get("tasks_sha256") != tasks_sha256
        or index.get("assets_index_sha256") != df001_assets_sha256
        or index.get("candidate_index_sha256") != candidate_hashes["candidate_index_sha256"]
        or index.get("candidate_sha256") != candidate_hashes["candidate_sha256"]
        or index.get("outcomes_sha256") != candidate_hashes["outcomes_sha256"]
        or index.get("simulator") != PIN
        or index.get("frames_shape") != [54, 68, 2, 96, 96, 3]
        or index.get("frames_dtype") != "uint8"
        or index.get("t_moved_counts") != {"1": 22, "2": 29}
        or index.get("exact_block5_frame_matches") != 54 * 68
        or index.get("frames_sha256") != sha256_file(frames_path)
    ):
        raise ValueError("Frozen RANKING-002 prepared frames identity mismatch")
    with np.load(frames_path, allow_pickle=False) as archive:
        frames = archive["frames"]
    if frames.shape != (54, 68, 2, 96, 96, 3) or frames.dtype != np.uint8:
        raise ValueError("Frozen RANKING-002 frame array has invalid shape or dtype")
    return index, frames, sha256_file(index_path)


def evaluate_ranking(
    *,
    model,
    dataset,
    encoder,
    env,
    tasks_record: dict,
    candidate_record: dict,
    outcomes: dict,
    horizon_frames: np.ndarray,
    task_directory: Path,
    run_id: str,
    device: str,
    output: Path,
) -> tuple[list[dict], dict]:
    tasks = tasks_record["scopes"]["matched"]
    candidates_by_task = candidate_record["tasks"]
    states, terminal_images = outcomes["states"], outcomes["terminal_images"]
    if (
        len(tasks) != 54
        or len(candidates_by_task) != 54
        or states.shape != (54, 68, 6, 7)
        or terminal_images.shape != (54, 68, 96, 96, 3)
    ):
        raise ValueError("Frozen RANKING-001 task/outcome population mismatch")
    task_reports = []
    for task_index, (task, candidate_task) in enumerate(zip(tasks, candidates_by_task)):
        if (
            candidate_task.get("task_id") != task.get("task_id")
            or candidate_task.get("task_index") != task.get("task_index")
            or candidate_task.get("expert_episode_id") != task.get("episode_id")
            or len(candidate_task.get("candidates", [])) != 68
        ):
            raise ValueError("Frozen candidate task order or identity mismatch")
        initial_state, recorded_actions = episode_data(
            dataset.prepared, task["episode_id"]
        )
        frames, blocks = reset_prefix(
            env, initial_state, recorded_actions, task["offset"]
        )
        if not np.array_equal(env._get_obs(), np.asarray(task["start_state"])):
            raise ValueError(f"Frozen prefix start mismatch: {task['task_id']}")
        begin = max(0, len(frames) - 3)
        context_features = encode_images(encoder, frames[begin:], device=device)
        observed_blocks = blocks[begin : len(frames) - 1]
        if len(observed_blocks) != len(context_features) - 1:
            raise ValueError("LEWM ranking context/actions are not aligned")
        if observed_blocks:
            observed_actions = np.stack(
                [dataset.normalizer.apply(block).reshape(10) for block in observed_blocks]
            ).astype(np.float32)
            observed = torch.from_numpy(observed_actions)[None].to(device)
        else:
            observed = torch.empty((1, 0, 10), dtype=torch.float32, device=device)
        raw = np.asarray(
            [candidate["actions"] for candidate in candidate_task["candidates"]],
            dtype=np.float64,
        )
        if raw.shape != (68, 25, 2) or not np.isfinite(raw).all():
            raise ValueError("Frozen ranking actions must be finite (68,25,2)")
        normalized = dataset.normalizer.apply(raw.reshape(-1, 2)).reshape(68, 5, 10)
        initial = context_features[None].expand(68, -1, -1)
        observed_candidates = observed.expand(68, -1, -1)
        future_actions = torch.from_numpy(normalized).to(device)
        predicted_all = sliding_rollout(
            model, initial, observed_candidates, future_actions
        )
        true = {
            1: _encode_resized(encoder, horizon_frames[task_index, :, 0], device=device),
            2: _encode_resized(encoder, horizon_frames[task_index, :, 1], device=device),
            5: _encode_resized(encoder, terminal_images[task_index], device=device),
        }
        with Image.open(goal_image_path(task_directory, task)) as image:
            goal_feature = encode_images(
                encoder, [np.asarray(image.convert("RGB"))], device=device
            )[0]
        task_horizons = {}
        for horizon in RANKING_HORIZONS:
            prediction = predicted_all[:, RANKING_OUTPUT_INDEX[horizon]]
            horizon_goal = (
                states[task_index, 0, horizon].astype(np.float64)
                if horizon in (1, 2)
                else None
            )
            metric = _score_horizon(
                candidate_task["candidates"],
                prediction,
                true[horizon],
                states[task_index, :, horizon],
                horizon_goal,
                np.asarray(task["goal_state"], dtype=np.float64),
                goal_feature,
            )
            distances = np.asarray(metric["predicted_feature_distances"])
            picked, expert_rank = distractor_pick(distances)
            metric["selection_among_63_distractors"] = {
                "candidate_index": picked,
                "label": candidate_task["candidates"][picked]["label"],
                "expert_rank_among_64_recorded": expert_rank,
            }
            metric["goal_feature_source"] = (
                "frozen five-block task goal"
                if horizon == 5
                else "expert candidate frame at this horizon"
            )
            task_horizons[str(horizon)] = metric
        row = {
            "run_id": run_id,
            "task_id": task["task_id"],
            "task_index": task["task_index"],
            "episode_id": task["episode_id"],
            "family_id": task["family_id"],
            "offset": task["offset"],
            "context_features": len(context_features),
            "context_actions": len(observed_blocks),
            "future_feature_inputs": 0,
            "horizons": task_horizons,
        }
        write_json_new(output / (task["task_id"] + ".json"), row)
        task_reports.append(row)
        print("LEWM_RANKING_TASK_DONE", task["task_id"], flush=True)
    ranks = {
        str(horizon): [
            row["horizons"][str(horizon)]["expert_rank_predicted_recorded64"]
            for row in task_reports
        ]
        for horizon in RANKING_HORIZONS
    }
    summary = {
        "tasks": len(task_reports),
        "sample_calls": len(task_reports),
        "candidate_sequences_scored": 54 * 68,
        "horizons": {
            horizon: {
                "expert_rank_median": float(np.median(values)),
                "expert_rank_q25": float(np.quantile(values, 0.25)),
                "expert_rank_q75": float(np.quantile(values, 0.75)),
                "rank1_count": int(np.count_nonzero(np.asarray(values) == 1.0)),
            }
            for horizon, values in ranks.items()
        },
    }
    return task_reports, summary


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    for name in (
        "assets",
        "df001-assets",
        "training-run",
        "checkpoint",
        "encoder-checkpoint",
        "tasks",
        "candidates",
        "prepared",
        "simulator-source",
        "output",
    ):
        result.add_argument("--" + name, type=Path, required=True)
    result.add_argument("--run-id", choices=RUN_IDS, required=True)
    result.add_argument("--evaluation-code-revision", required=True)
    result.add_argument("--expected-gpu-uuid", required=True)
    result.add_argument("--planning-config", type=Path, default=Path("scripts/planning/recipe.json"))
    result.add_argument("--batch-size", type=int, default=128)
    return result


def main() -> None:
    args = parser().parse_args()
    for name in (
        "assets",
        "df001_assets",
        "training_run",
        "checkpoint",
        "encoder_checkpoint",
        "tasks",
        "candidates",
        "prepared",
        "simulator_source",
        "output",
        "planning_config",
    ):
        setattr(args, name, getattr(args, name).resolve())
    if args.output.exists():
        raise FileExistsError("LEWM evaluation output must be fresh")
    repository_root = Path(
        subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip()
    ).resolve()
    if repository_root == args.output or repository_root in args.output.parents:
        raise ValueError("LEWM evaluation output must be outside the source checkout")
    protected_roots = (
        args.training_run.resolve(),
        args.assets.parent.resolve(),
        args.df001_assets.parent.resolve(),
        args.encoder_checkpoint.parent.resolve(),
        args.tasks.parent.resolve(),
        args.candidates.resolve(),
        args.prepared.resolve(),
        args.simulator_source.resolve(),
    )
    if any(
        protected == args.output
        or protected in args.output.parents
        or args.output in protected.parents
        for protected in protected_roots
    ):
        raise ValueError("LEWM evaluation output overlaps a frozen input root")
    if args.batch_size < 1:
        raise ValueError("Evaluation batch size must be positive")
    verify_evaluation_source(args.evaluation_code_revision)
    if args.checkpoint.resolve() != (args.training_run / "checkpoints/epoch-100.pt").resolve():
        raise ValueError("Evaluation only accepts the retained final epoch-100 checkpoint")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.expected_gpu_uuid:
        raise ValueError("CUDA_VISIBLE_DEVICES must match the approved evaluation UUID")
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report_path = args.training_run / "training_report.json"
    ledger_path = args.training_run / "run_state.json"
    record_path = args.training_run / "run_record.json"
    try:
        if not all(path.is_file() for path in (report_path, ledger_path, record_path, args.checkpoint)):
            raise FileNotFoundError("Final LEWM checkpoint and all original training records are required")
        assets_sha256 = sha256_file(args.assets)
        df001_assets_sha256 = sha256_file(args.df001_assets)
        training_report_sha256 = sha256_file(report_path)
        training_ledger_sha256 = sha256_file(ledger_path)
        training_record_sha256 = sha256_file(record_path)
        report = json.loads(report_path.read_text())
        ledger = json.loads(ledger_path.read_text())
        run_record = json.loads(record_path.read_text())
        checkpoint_sha256 = sha256_file(args.checkpoint)
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        identity_digest = identity_digest_for_training(state["identity"])
        identity = validate_final_training_artifacts(
            run_id=args.run_id,
            code_revision=TRAINING_REVISION,
            assets_sha256=assets_sha256,
            checkpoint_sha256=checkpoint_sha256,
            state=state,
            report=report,
            ledger=ledger,
            run_record=run_record,
            identity_sha256=identity_digest,
            checkpoint_path=args.checkpoint,
        )
        dataset, encoder_identity = _load_run_dataset(args.assets, args.run_id)
        validate_validation_dataset_identity(
            identity.get("validation_dataset_identity"), dataset.identity
        )
        validate_validation_dataset_identity(
            report.get("validation_dataset_identity"), dataset.identity
        )
        if (
            identity.get("encoder_assets") != encoder_identity
            or dataset.normalizer.digest != ACTION_NORMALIZER_DIGEST
        ):
            raise ValueError("Training encoder/cache/normalizer identity differs from current assets")
        if args.run_id.startswith("D-") and not encoder_identity.get("eligibility_exception"):
            raise ValueError("D raw-feature gate exception must remain visible")
        if args.run_id.startswith("C-") != bool(dataset.transform is not None):
            raise ValueError("C must apply its bound transform once; all other arms stay raw")
        probe_info = encoder_identity["probe"]
        probe_path = Path(probe_info["path"])
        if sha256_file(probe_path / "manifest.json") != probe_info["manifest_sha256"]:
            raise ValueError("Saved MLP pose-probe manifest changed")
        probe = load_probe(probe_path, probe_info["identity"])
        encoder_checkpoint_sha256 = sha256_file(args.encoder_checkpoint)
        if encoder_checkpoint_sha256 != encoder_identity["encoder_checkpoint_sha256"]:
            raise ValueError("Encoder checkpoint differs from the training-bound assets")

        if (
            sha256_file(report_path) != training_report_sha256
            or sha256_file(ledger_path) != training_ledger_sha256
            or sha256_file(record_path) != training_record_sha256
        ):
            raise ValueError("Training records changed during evaluation preflight")
        with gpu_ownership(args.expected_gpu_uuid):
            gpu_uuid = require_single_gpu()
            if gpu_uuid != args.expected_gpu_uuid:
                raise ValueError("Visible evaluation GPU UUID differs from approved mapping")
            encoder = load_visual_encoder(
                args.encoder_checkpoint, encoder_identity, dataset, device="cuda:0"
            )
            model = _load_final_predictor(state, device="cuda:0")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.cuda.reset_peak_memory_stats()
            prediction = evaluate_known_actions(
                model, dataset, probe, device="cuda:0", batch_size=args.batch_size
            )
            write_json_new(args.output / "known-action-report.json", prediction)

            planning_config = PlanningConfig.load(args.planning_config)
            tasks_record = json.loads(args.tasks.read_text())
            tasks_record["tasks_source_path"] = str(args.tasks)
            tasks_sha256 = sha256_file(args.tasks)
            if (
                tasks_sha256 != RANKING_INPUT_HASHES["tasks"]
                or df001_assets_sha256 != RANKING_INPUT_HASHES["df001_assets"]
            ):
                raise ValueError("RANKING-001 task/asset input is not the frozen population")
            validate_tasks(
                tasks_record,
                dataset.prepared,
                planning_config,
                assets_sha256=df001_assets_sha256,
                revision=PLANNING_TASK_REVISION,
                normalizer=dataset.normalizer,
            )
            candidate_index, candidate_record, outcomes, candidate_hashes = load_frozen_candidate_inputs(
                args.candidates, args.tasks, args.df001_assets
            )
            if candidate_hashes != {
                "candidate_index_sha256": RANKING_INPUT_HASHES["candidate_index"],
                "candidate_sha256": RANKING_INPUT_HASHES["candidates"],
                "outcomes_sha256": RANKING_INPUT_HASHES["outcomes"],
            }:
                raise ValueError("RANKING-001 candidate/outcome hashes changed")
            prepared_index, horizon_frames, horizon_index_sha256 = validate_prepared_ranking(
                prepared_root=args.prepared,
                tasks_sha256=tasks_sha256,
                df001_assets_sha256=df001_assets_sha256,
                candidate_hashes=candidate_hashes,
            )
            if (
                prepared_index.get("hdf5_sha256")
                != dataset.prepared.manifest["source"]["hdf5_sha256"]
                or Path(prepared_index.get("tasks_source_path", "")).resolve()
                != args.tasks.resolve()
                or Path(prepared_index.get("simulator_source", "")).resolve()
                != args.simulator_source.resolve()
            ):
                raise ValueError("Prepared ranking dataset/simulator source differs")
            del candidate_index
            environment = simulator_class(args.simulator_source)(resolution=224, relative=True)
            try:
                ranking_rows, ranking_summary = evaluate_ranking(
                    model=model,
                    dataset=dataset,
                    encoder=encoder,
                    env=environment,
                    tasks_record=tasks_record,
                    candidate_record=candidate_record,
                    outcomes=outcomes,
                    horizon_frames=horizon_frames,
                    task_directory=args.tasks.parent,
                    run_id=args.run_id,
                    device="cuda:0",
                    output=args.output,
                )
            finally:
                environment.close()
        ranking_hashes = {
            row["task_id"]: sha256_file(args.output / (row["task_id"] + ".json"))
            for row in ranking_rows
        }
        if (
            sha256_file(args.checkpoint) != checkpoint_sha256
            or sha256_file(args.assets) != assets_sha256
            or sha256_file(args.df001_assets) != df001_assets_sha256
            or sha256_file(args.encoder_checkpoint) != encoder_checkpoint_sha256
            or sha256_file(report_path) != training_report_sha256
            or sha256_file(ledger_path) != training_ledger_sha256
            or sha256_file(record_path) != training_record_sha256
        ):
            raise ValueError("Frozen training checkpoint or assets changed during evaluation")
        final_report = {
            "format": "lewm001-fixed-evaluation-v1",
            "status": "completed",
            "run_id": args.run_id,
            "evaluation_code_revision": args.evaluation_code_revision,
            "training_revision": TRAINING_REVISION,
            "training_identity": identity,
            "training_report_sha256": training_report_sha256,
            "training_ledger_sha256": training_ledger_sha256,
            "training_record_sha256": training_record_sha256,
            "training_checkpoint_sha256": checkpoint_sha256,
            "training_checkpoint_path": str(args.checkpoint),
            "recipe_digest": recipe_digest(),
            "assets_sha256": assets_sha256,
            "df001_assets_sha256": df001_assets_sha256,
            "encoder_identity": encoder_identity,
            "encoder_gate_eligibility": encoder_identity.get(
                "encoder_eligible",
                encoder_identity.get("evaluation_eligible", "not-recorded"),
            ),
            "encoder_eligibility_exception": encoder_identity.get(
                "eligibility_exception"
            ),
            "encoder_checkpoint_sha256": encoder_checkpoint_sha256,
            "encoder_feature_space": "effective-feature-space; C saved transform once; D approved raw gate exception preserved",
            "validation_dataset_identity": dataset.identity,
            "known_action_report_sha256": sha256_file(args.output / "known-action-report.json"),
            "copy_last_reference": prediction["copy_last_reference"],
            "candidate_index_sha256": candidate_hashes["candidate_index_sha256"],
            "candidate_sha256": candidate_hashes["candidate_sha256"],
            "outcomes_sha256": candidate_hashes["outcomes_sha256"],
            "tasks_sha256": tasks_sha256,
            "prepared_index_sha256": horizon_index_sha256,
            "prepared_frames_sha256": prepared_index["frames_sha256"],
            "simulator": PIN,
            "simulator_source": str(args.simulator_source),
            "known_action_windows": len(dataset),
            "ranking": ranking_summary,
            "ranking_task_report_sha256": ranking_hashes,
            "optimizer_updates": 0,
            "precision": "FP32 model.eval inference",
            "evaluation_gpu_uuid": gpu_uuid,
            "evaluation_gpu_name": torch.cuda.get_device_name(0),
            "environment": environment_record(),
            "elapsed_seconds": time.monotonic() - start,
            "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
        }
        write_json_new(args.output / "report.json", final_report)
        print("LEWM_EVALUATION_REPORT", json.dumps(final_report, sort_keys=True), flush=True)
    except BaseException as error:
        if not (args.output / "failure.json").exists():
            write_json_new(
                args.output / "failure.json",
                {
                    "status": "failed",
                    "run_id": args.run_id,
                    "evaluation_code_revision": args.evaluation_code_revision,
                    "training_revision": TRAINING_REVISION,
                    "exception": type(error).__name__,
                    "message": str(error),
                    "training_checkpoint_sha256": checkpoint_sha256 if "checkpoint_sha256" in locals() else None,
                },
            )
        raise


def identity_digest_for_training(identity: dict) -> str:
    return identity["run_identity_sha256"]


if __name__ == "__main__":
    main()
