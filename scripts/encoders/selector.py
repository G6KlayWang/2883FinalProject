"""Select distractor actions by frozen encoder true-feature distance."""

from contextlib import contextmanager
from pathlib import Path
import argparse
import fcntl
import json
import subprocess
import time

import numpy as np

from scripts.data.file_io import sha256_file, write_json_new
from scripts.encoders.artifacts import new_directory
from scripts.planning.simulator import PIN
from scripts.ranking.horizon_provenance import load_frozen_candidate_inputs


TRAINING_REVISION = "b6f533fa665091ed8d923f95446aaad97faac373"
BASE_REVISION = TRAINING_REVISION
SELECTOR_FILES = {
    "scripts/encoders/selector.py",
    "scripts/encoders/tests/test_selector.py",
}
RUN_ARMS = {
    "D-rho10-seed0": "D",
    "E-rho10-seed0": "E",
    "G-rho10-seed0": "G",
}
CONTROL_ENCODER_IDENTITIES = {
    "A-seed0": (0, "A-rho10-seed0"),
    "B-seed0": (0, "B-rho10-seed0"),
    "C-seed0": (0, "C-rho0.25-seed0"),
    "A-seed1": (1, "A-selected-seed1"),
    "B-seed1": (1, "B-selected-seed1"),
    "C-seed1": (1, "C-selected-seed1"),
}
CONTROL_RUNS = tuple(CONTROL_ENCODER_IDENTITIES)
CANDIDATE_COUNT = 68
DISTRACTOR_START = 1
DISTRACTOR_STOP = 64
HORIZONS = (1, 2, 5)
RANKING002_REVISION = "30be128684ba743bcf84d1fa14628512143caf73"
PLANNING_TASK_REVISION = "3368e757bdc40cd6549e1a5d34ecbf857ac58105"


def verify_source(code_revision: str) -> None:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if head != code_revision:
        raise ValueError("Selector revision does not match HEAD")
    changed = set(
        subprocess.check_output(
            ["git", "diff", "--name-only", BASE_REVISION + "...HEAD"], text=True
        ).splitlines()
    )
    if changed != SELECTOR_FILES:
        raise ValueError("Selector source delta differs from the reviewed file set")
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise ValueError("Selector requires a clean reviewed checkout")


def average_ranks(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    boundaries = np.r_[
        0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1, len(values)
    ]
    ranks = np.empty(len(values), dtype=np.float64)
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        ranks[order[start:end]] = (start + end - 1) / 2
    return ranks


def spearman(first: np.ndarray, second: np.ndarray) -> float | None:
    if len(first) < 2:
        return None
    first_rank = average_ranks(first)
    second_rank = average_ranks(second)
    first_rank -= first_rank.mean()
    second_rank -= second_rank.mean()
    denominator = float(np.sqrt(np.square(first_rank).sum() * np.square(second_rank).sum()))
    if denominator == 0:
        return None
    return float(np.dot(first_rank, second_rank) / denominator)


def score_distractor_selection(
    candidates: list[dict],
    true_feature_distances: np.ndarray,
    physical_distances: np.ndarray,
) -> dict:
    """Pick the nearest of the 63 recorded distractors and score its physical rank."""
    feature = np.asarray(true_feature_distances, dtype=np.float64)
    physical = np.asarray(physical_distances, dtype=np.float64)
    if (
        len(candidates) != CANDIDATE_COUNT
        or feature.shape != (CANDIDATE_COUNT,)
        or physical.shape != (CANDIDATE_COUNT,)
        or not np.isfinite(feature).all()
        or not np.isfinite(physical).all()
    ):
        raise ValueError("Selector requires 68 finite candidate scores")
    for index, candidate in enumerate(candidates):
        if candidate.get("candidate_index", index) != index:
            raise ValueError("Candidate order is not canonical")
    distractor_slice = slice(DISTRACTOR_START, DISTRACTOR_STOP)
    selected_index = DISTRACTOR_START + int(np.argmin(feature[distractor_slice]))
    distractor_ranks = average_ranks(physical[distractor_slice]) + 1.0
    selected_rank = float(distractor_ranks[selected_index - DISTRACTOR_START])
    return {
        "selected_candidate_index": selected_index,
        "selected_candidate_label": candidates[selected_index]["label"],
        "selected_true_feature_distance_squared": float(feature[selected_index]),
        "selected_physical_distance_px": float(physical[selected_index]),
        "selected_physical_rank_among_63": selected_rank,
        "spearman_true_feature_vs_physical_distance_among_63": spearman(
            feature[distractor_slice], physical[distractor_slice]
        ),
    }


def _validate_candidate_declaration(candidate_record: dict) -> None:
    expected_labels = ["E", *("D" for _ in range(63)), "N-0.1", "N-0.3", "N-1.0", "H"]
    for task in candidate_record.get("tasks", []):
        rows = task.get("candidates", [])
        if len(rows) != CANDIDATE_COUNT or [row.get("label") for row in rows] != expected_labels:
            raise ValueError("Frozen candidate labels/order differ from RANKING-001")
        for index, row in enumerate(rows):
            actions = np.asarray(row.get("actions"), dtype=np.float64)
            if (
                row.get("candidate_index", index) != index
                or actions.shape != (25, 2)
                or not np.isfinite(actions).all()
            ):
                raise ValueError("Frozen candidate sequence identity/shape mismatch")


def _encode_rgb(encoder, images: np.ndarray, *, device):
    import torch

    values = np.asarray(images)
    if values.dtype != np.uint8 or values.ndim != 4 or values.shape[1:] != (96, 96, 3):
        raise ValueError("Selector images must be uint8 (N,96,96,3)")
    batch = np.ascontiguousarray(values.transpose(0, 3, 1, 2), dtype=np.float32)
    batch /= np.float32(255)
    output = encoder(torch.from_numpy(batch).to(device))
    if output.shape != (len(values), 128) or not torch.isfinite(output).all():
        raise FloatingPointError("Encoder produced invalid selector features")
    return output


@contextmanager
def _run_lock(run_dir: Path):
    lock_path = run_dir.parent / ("." + run_dir.name + ".training.lock")
    with lock_path.open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _load_final_encoder(run_id: str, checkpoint: Path):
    from scripts.encoders.checkpoints import load_checkpoint
    from scripts.encoders.config import RunConfig
    from scripts.encoders.model import build_encoder

    if run_id not in RUN_ARMS or checkpoint.name != "step-030000.pt":
        raise ValueError("Selector accepts only declared D/E/G final checkpoints")
    run_dir = checkpoint.parent
    if run_dir.name != run_id:
        raise ValueError("Checkpoint parent directory must equal the run ID")
    checkpoint_sha = sha256_file(checkpoint)
    state = load_checkpoint(checkpoint)
    config = RunConfig.from_dict(state["config"])
    identity = state["identity"]
    run_identity = identity["run_identity"]
    expected_arm = RUN_ARMS[run_id]
    expected_digest = {
        "protocol_sha256": "35cf5e3585428e683455970563bdd072852469fd03f82cef3b01dad6953c191d",
        "protocol_addendum_sha256": "680d6ed8c6561f03933cac16c231483ce1e1ecdad2b6b50ef5bfdfb3e7784e43",
        "protocol_addendum_2_sha256": "50649287302896b1864f1908d4a22c4e12c455746b684a2fa082c84f893565bd",
    }
    declaration = run_identity["run_declaration"]
    if (
        state.get("checkpoint_role") != "final"
        or state.get("completed_updates") != 30_000
        or state.get("attempted_updates") != 30_000
        or state.get("scheduler", {}).get("completed_updates") != 30_000
        or state.get("sampler", {}).get("next_update") != 30_000
        or identity.get("config_hash") != config.digest()
        or config.profile != "production"
        or config.arm != expected_arm
        or config.rho != 10.0
        or config.seed != 0
        or config.optimizer.max_updates != 30_000
        or run_identity.get("code_revision") != TRAINING_REVISION
        or declaration.get("run_id") != run_id
        or declaration.get("protocol") != "ENCODER-003"
        or any(declaration.get(key) != value for key, value in expected_digest.items())
        or state.get("data_identity", {}).get("split") != "train"
        or run_identity.get("images") != state.get("data_identity")
    ):
        raise ValueError("Checkpoint is not the declared final ENCODER-003 run")
    ledger_path, record_path, report_path = (
        run_dir / "run_state.json",
        run_dir / "run_record.json",
        run_dir / "training_report.json",
    )
    ledger = json.loads(ledger_path.read_text())
    record = json.loads(record_path.read_text())
    report = json.loads(report_path.read_text())
    expected_identity = {
        "config_hash": identity["config_hash"],
        "run_identity": identity["run_identity"],
    }
    if (
        any(ledger.get(key) != value for key, value in expected_identity.items())
        or any(record.get(key) != value for key, value in expected_identity.items())
        or record.get("config") != state["config"]
        or ledger.get("completed_updates") != 30_000
        or ledger.get("attempted_updates") != 30_000
        or ledger.get("last_checkpoint_name") != checkpoint.name
        or ledger.get("last_checkpoint_sha256") != checkpoint_sha
        or report.get("status") != "candidate"
        or report.get("completed_updates") != 30_000
        or report.get("attempted_updates") != 30_000
        or report.get("checkpoint_sha256") != checkpoint_sha
        or report.get("config_hash") != config.digest()
        or report.get("reporting_revision") != TRAINING_REVISION
        or report.get("run_declaration", {}).get("run_id") != run_id
    ):
        raise ValueError("Final checkpoint, ledger, record, and report disagree")
    encoder = build_encoder(config.seed, config.projector_hidden)
    encoder.load_state_dict(state["model"])
    encoder.eval().requires_grad_(False)
    if encoder.training:
        raise ValueError("Selector encoder must be in evaluation mode")
    return encoder, config, {
        "checkpoint_sha256": checkpoint_sha,
        "config_hash": config.digest(),
        "training_revision": run_identity["code_revision"],
        "training_report_sha256": sha256_file(report_path),
        "run_record_sha256": sha256_file(record_path),
        "run_state_sha256": sha256_file(ledger_path),
        "run_identity": run_identity,
        "checkpoint_role": state["checkpoint_role"],
        "completed_updates": state["completed_updates"],
    }


def _validate_prepared(
    prepared: Path,
    tasks_path: Path,
    candidate_index: dict,
    hashes: dict,
):
    index_path = prepared / "index.json"
    frames_path = prepared / "horizon_frames.npz"
    index = json.loads(index_path.read_text())
    if (
        index.get("status") != "completed"
        or index.get("code_revision") != RANKING002_REVISION
        or index.get("planning_task_revision") != PLANNING_TASK_REVISION
        or index.get("simulator") != PIN
        or index.get("candidate_revision") != candidate_index.get("code_revision")
        or index.get("hdf5_sha256")
        != candidate_index.get("dataset_source", {}).get("hdf5_sha256")
        or Path(index.get("tasks_source_path", "")).resolve()
        != tasks_path.resolve()
        or index.get("tasks_sha256") != hashes["tasks_sha256"]
        or index.get("assets_index_sha256") != hashes["assets_index_sha256"]
        or index.get("candidate_index_sha256") != hashes["candidate_index_sha256"]
        or index.get("candidate_sha256") != hashes["candidate_sha256"]
        or index.get("outcomes_sha256") != hashes["outcomes_sha256"]
        or index.get("frames_file") != frames_path.name
        or index.get("frames_sha256") != sha256_file(frames_path)
        or index.get("frames_shape") != [54, 68, 2, 96, 96, 3]
        or index.get("frames_dtype") != "uint8"
        or index.get("exact_block5_frame_matches") != 54 * 68
    ):
        raise ValueError("RANKING-002 prepared frame identity mismatch")
    with np.load(frames_path, allow_pickle=False) as archive:
        frames = archive["frames"]
    if frames.shape != (54, 68, 2, 96, 96, 3) or frames.dtype != np.uint8:
        raise ValueError("Prepared horizon frames have invalid shape or dtype")
    return index, frames, index_path, frames_path


def _goal_image(task: dict, tasks_path: Path) -> np.ndarray:
    from PIL import Image

    path = tasks_path.parent / task["goal_image"]
    if (
        path.parent.resolve() != tasks_path.parent.resolve()
        or sha256_file(path) != task["goal_image_sha256"]
    ):
        raise ValueError("Frozen goal image changed or escaped the task directory")
    with Image.open(path) as image:
        resized = image.convert("RGB").resize((96, 96), Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.uint8).copy()


def _candidate_rows(
    candidate_task: dict, states: np.ndarray, task: dict
) -> list[list[dict]]:
    candidates = candidate_task["candidates"]
    goal5 = np.asarray(task["goal_state"], dtype=np.float64)
    if (
        len(candidates) != CANDIDATE_COUNT
        or states.shape != (68, 6, 7)
        or not np.isfinite(states).all()
        or goal5.shape != (7,)
        or not np.isfinite(goal5).all()
    ):
        raise ValueError("Frozen candidate/state population has invalid shape")
    results = []
    for horizon in HORIZONS:
        goal = (
            states[0, horizon].astype(np.float64)
            if horizon < 5
            else goal5
        )
        results.append(
            [
                _physical_metrics(state.astype(np.float64), goal)
                for state in states[:, horizon]
            ]
        )
    return results


def _physical_metrics(state: np.ndarray, goal: np.ndarray) -> dict:
    t_position = float(np.linalg.norm(state[2:4] - goal[2:4]))
    angle = float(abs((state[4] - goal[4] + np.pi) % (2 * np.pi) - np.pi))
    pusher = float(np.linalg.norm(state[:2] - goal[:2]))
    native_position = float(np.linalg.norm(state[:4] - goal[:4]))
    return {
        "T_position_px": t_position,
        "T_angle_rad": angle,
        "pusher_position_px": pusher,
        "native_position_distance": native_position,
        "native_success": bool(native_position < 20 and angle < np.pi / 9),
    }


def _summarize(rows: list[dict], horizon: int) -> dict:
    selected = [row["horizons"][str(horizon)]["selected"] for row in rows]
    ranks = np.asarray([item["selected_physical_rank_among_63"] for item in selected])
    distances = np.asarray([item["selected_physical_distance_px"] for item in selected])
    correlations = [
        item["spearman_true_feature_vs_physical_distance_among_63"]
        for item in selected
        if item["spearman_true_feature_vs_physical_distance_among_63"] is not None
    ]
    successes = sum(bool(item["physical"]["native_success"]) for item in selected)
    return {
        "tasks": len(selected),
        "selected_successes": successes,
        "selected_success_rate": successes / len(selected),
        "selected_physical_distance_px_median": float(np.median(distances)),
        "selected_physical_rank_among_63_median": float(np.median(ranks)),
        "task_spearman_true_feature_vs_physical_median": (
            float(np.median(correlations)) if correlations else None
        ),
        "task_spearman_valid_count": len(correlations),
    }


def _evaluate_task(
    *,
    task: dict,
    candidate_task: dict,
    states: np.ndarray,
    frames: np.ndarray,
    terminal_images: np.ndarray,
    encoder,
    tasks_path: Path,
    device,
) -> dict:
    encoded = {}
    for horizon, images in (
        (1, frames[:, 0]),
        (2, frames[:, 1]),
        (5, terminal_images),
    ):
        encoded[horizon] = _encode_rgb(encoder, images, device=device)
    goal5 = _encode_rgb(encoder, _goal_image(task, tasks_path)[None], device=device)[0]
    physical_by_horizon = _candidate_rows(candidate_task, states, task)
    horizons = {}
    for horizon, physical in zip(HORIZONS, physical_by_horizon):
        goal_feature = encoded[horizon][0] if horizon < 5 else goal5
        distances = (
            (encoded[horizon] - goal_feature[None]).square().sum(-1).cpu().numpy()
        )
        physical_distances = np.asarray(
            [row["native_position_distance"] for row in physical], dtype=np.float64
        )
        selected = score_distractor_selection(
            candidate_task["candidates"], distances, physical_distances
        )
        selected_index = selected["selected_candidate_index"]
        selected["physical"] = physical[selected_index]
        selected["episode_id"] = candidate_task["candidates"][selected_index][
            "episode_id"
        ]
        selected["offset"] = candidate_task["candidates"][selected_index]["offset"]
        horizons[str(horizon)] = {
            "goal_feature_source": (
                "expert_candidate_frame_at_horizon"
                if horizon < 5
                else "frozen_task_goal_image"
            ),
            "selected": selected,
            "distractor_true_feature_distances_squared": distances[1:64].tolist(),
            "distractor_physical_distances_px": physical_distances[1:64].tolist(),
            "distractor_success_count": sum(
                bool(row["native_success"]) for row in physical[1:64]
            ),
        }
    return {
        "task_id": task["task_id"],
        "task_index": task["task_index"],
        "episode_id": task["episode_id"],
        "family_id": task["family_id"],
        "offset": task["offset"],
        "horizons": horizons,
    }


def _validate_control_encoder_identity(encoder_identity: dict, control_run_id: str) -> None:
    try:
        expected_seed, expected_encoder_run_id = CONTROL_ENCODER_IDENTITIES[
            control_run_id
        ]
    except KeyError as error:
        raise ValueError(f"Unknown archived control run: {control_run_id}") from error

    expected_arm = control_run_id.split("-", maxsplit=1)[0]
    if (
        encoder_identity.get("arm") != expected_arm
        or encoder_identity.get("encoder_seed") != expected_seed
        or encoder_identity.get("encoder_run_id") != expected_encoder_run_id
        or not encoder_identity.get("encoder_checkpoint_sha256")
    ):
        raise ValueError(
            f"Archived control encoder identity mismatch: {control_run_id}"
        )


def _control_run(
    control_root: Path,
    run_id: str,
    hashes: dict,
    prepared_hash: str,
    candidate_record: dict,
) -> dict:
    report_path = control_root / "primary-50k" / run_id / "report.json"
    report = json.loads(report_path.read_text())
    if (
        report.get("status") != "completed"
        or report.get("run_id") != run_id
        or report.get("evaluation_code_revision") != RANKING002_REVISION
        or report.get("tasks") != 54
        or report.get("candidate_index_sha256") != hashes["candidate_index_sha256"]
        or report.get("candidate_sha256") != hashes["candidate_sha256"]
        or report.get("tasks_sha256") != hashes["tasks_sha256"]
        or report.get("assets_index_sha256") != hashes["assets_index_sha256"]
        or report.get("horizon_index_sha256") != prepared_hash
    ):
        raise ValueError(f"Archived encoder comparison is not bound to inputs: {run_id}")
    task_hashes = report.get("task_report_sha256", {})
    matched_tasks = {}
    tasks = json.loads(Path(hashes["tasks_path"]).read_text())["scopes"]["matched"]
    candidate_tasks = candidate_record["tasks"]
    if set(task_hashes) != {task["task_id"] for task in tasks}:
        raise ValueError(f"Archived comparison task set mismatch: {run_id}")
    for task, candidate_task in zip(tasks, candidate_tasks):
        task_id = task["task_id"]
        path = report_path.parent / (task_id + ".json")
        if task_hashes.get(task_id) != sha256_file(path):
            raise ValueError(f"Archived comparison task hash mismatch: {run_id}/{task_id}")
        row = json.loads(path.read_text())
        if (
            row.get("task_id") != task_id
            or row.get("run_id") != run_id
            or row.get("task_index") != task["task_index"]
            or row.get("episode_id") != task["episode_id"]
            or row.get("family_id") != task["family_id"]
            or row.get("offset") != task["offset"]
        ):
            raise ValueError(f"Archived comparison task identity mismatch: {run_id}/{task_id}")
        if candidate_task.get("task_id") != task_id or candidate_task.get(
            "task_index"
        ) != task["task_index"]:
            raise ValueError("Frozen candidate task ordering changed")
        for horizon in HORIZONS:
            candidates = row["horizons"][str(horizon)]["candidates"]
            if len(candidates) != CANDIDATE_COUNT or any(
                actual.get("candidate_index") != index
                or actual.get("label") != expected["label"]
                for index, (actual, expected) in enumerate(
                    zip(candidates, candidate_task["candidates"])
                )
            ):
                raise ValueError(
                    f"Archived comparison candidate order mismatch: {run_id}/{task_id}"
                )
        matched_tasks[task_id] = row
    encoder_identity = report.get("encoder_identity", {})
    _validate_control_encoder_identity(encoder_identity, run_id)
    return {
        "report": report,
        "report_sha256": sha256_file(report_path),
        "encoder_identity": encoder_identity,
        "tasks": matched_tasks,
    }


def _control_metrics(control: dict, task_rows: list[dict], horizon: int) -> dict:
    selected_items = []
    for task in task_rows:
        row = control["tasks"][task["task_id"]]
        horizon_row = row["horizons"][str(horizon)]
        feature = np.asarray(horizon_row["true_feature_distances"], dtype=np.float64)
        candidate_metrics = horizon_row["candidates"]
        if feature.shape != (68,) or len(candidate_metrics) != 68:
            raise ValueError("Archived comparison has invalid candidate population")
        physical_field = (
            "physical_to_horizon_goal" if horizon < 5 else "physical_to_five_block_goal"
        )
        physical_rows = [candidate[physical_field] for candidate in candidate_metrics]
        distances = np.asarray(
            [entry["native_position_distance"] for entry in physical_rows], dtype=np.float64
        )
        selected = score_distractor_selection(
            candidate_metrics, feature, distances
        )
        selected_index = selected["selected_candidate_index"]
        selected["physical"] = physical_rows[selected_index]
        selected_items.append(selected)
    fake_rows = [
        {"horizons": {str(horizon): {"selected": item}}}
        for item in selected_items
    ]
    return _summarize(fake_rows, horizon)


def evaluate(
    *,
    run_id: str,
    checkpoint: Path,
    candidates_path: Path,
    tasks_path: Path,
    assets_path: Path,
    prepared: Path,
    control_root: Path,
    output: Path,
    code_revision: str,
) -> dict:
    import torch

    from scripts.encoders.checkpoints import parameter_digest
    from scripts.encoders.environment import environment_record
    from scripts.encoders.runtime import require_single_gpu

    verify_source(code_revision)
    if output.exists():
        raise FileExistsError("Selector output must be fresh")
    encoder, config, training = _load_final_encoder(run_id, checkpoint)
    input_index, candidate_record, outcomes, candidate_hashes = load_frozen_candidate_inputs(
        candidates_path, tasks_path, assets_path
    )
    _validate_candidate_declaration(candidate_record)
    hashes = {
        **candidate_hashes,
        "tasks_sha256": sha256_file(tasks_path),
        "assets_index_sha256": sha256_file(assets_path),
        "tasks_path": str(tasks_path.resolve()),
    }
    _, frames, prepared_index_path, frames_path = _validate_prepared(
        prepared, tasks_path, input_index, hashes
    )
    tasks_record = json.loads(tasks_path.read_text())
    task_rows = tasks_record["scopes"]["matched"]
    candidate_tasks = candidate_record["tasks"]
    if len(task_rows) != 54 or len(candidate_tasks) != 54:
        raise ValueError("Selector requires the frozen 54-task candidate population")
    for task, candidate_task in zip(task_rows, candidate_tasks):
        if candidate_task.get("task_id") != task.get("task_id") or candidate_task.get(
            "task_index"
        ) != task.get("task_index"):
            raise ValueError("Candidate/task ordering differs from frozen manifest")
    controls = {
        control_id: _control_run(
            control_root,
            control_id,
            hashes,
            sha256_file(prepared_index_path),
            candidate_record,
        )
        for control_id in CONTROL_RUNS
    }
    device = torch.device("cuda:0")
    gpu_uuid = require_single_gpu()
    encoder = encoder.to(device).eval().requires_grad_(False)
    original_model_digest = parameter_digest(encoder)
    model_state = {name: value.detach().clone() for name, value in encoder.state_dict().items()}
    started = time.monotonic()
    task_reports = []
    run_dir = checkpoint.parent
    with _run_lock(run_dir):
        ledger = json.loads((run_dir / "run_state.json").read_text())
        if (
            sha256_file(run_dir / "run_state.json")
            != training["run_state_sha256"]
            or sha256_file(run_dir / "run_record.json")
            != training["run_record_sha256"]
            or sha256_file(run_dir / "training_report.json")
            != training["training_report_sha256"]
            or
            ledger.get("last_checkpoint_sha256") != training["checkpoint_sha256"]
            or ledger.get("completed_updates") != 30_000
            or ledger.get("attempted_updates") != 30_000
        ):
            raise ValueError("Training ledger changed before selector evaluation")
        with torch.inference_mode():
            for task_index, (task, candidate_task) in enumerate(zip(task_rows, candidate_tasks)):
                task_reports.append(
                    _evaluate_task(
                        task=task,
                        candidate_task=candidate_task,
                        states=outcomes["states"][task_index],
                        frames=frames[task_index],
                        terminal_images=outcomes["terminal_images"][task_index],
                        encoder=encoder,
                        tasks_path=tasks_path,
                        device=device,
                    )
                )
                if task_index % 9 == 8:
                    print(f"SELECTOR_TASKS_DONE {run_id} {task_index + 1}/54", flush=True)
        if any(not torch.equal(value, encoder.state_dict()[name]) for name, value in model_state.items()):
            raise ValueError("Selector evaluation mutated encoder parameters or buffers")
        if parameter_digest(encoder) != original_model_digest:
            raise ValueError("Selector evaluation changed encoder parameters")
        if sha256_file(checkpoint) != training["checkpoint_sha256"]:
            raise ValueError("Checkpoint changed during selector evaluation")
        after_ledger = json.loads((run_dir / "run_state.json").read_text())
        if after_ledger != ledger:
            raise ValueError("Training ledger changed during selector evaluation")
        with new_directory(output) as published:
            for row in task_reports:
                write_json_new(published / f"{row['task_id']}.json", row)
            summaries = {
                str(horizon): _summarize(task_reports, horizon)
                for horizon in HORIZONS
            }
            control_summaries = {
                run: {
                    "report_sha256": controls[run]["report_sha256"],
                    "training_revision": controls[run]["report"].get(
                        "training_revision"
                    ),
                    "evaluation_code_revision": controls[run]["report"].get(
                        "evaluation_code_revision"
                    ),
                    "encoder_checkpoint_sha256": controls[run][
                        "encoder_identity"
                    ]["encoder_checkpoint_sha256"],
                    "summary": {
                        str(horizon): _control_metrics(
                            controls[run], task_rows, horizon
                        )
                        for horizon in HORIZONS
                    },
                }
                for run in CONTROL_RUNS
            }
            report = {
                "status": "completed",
                "run_id": run_id,
                "arm": config.arm,
                "rho": config.rho,
                "seed": config.seed,
                "training_revision": training["training_revision"],
                "evaluation_code_revision": code_revision,
                "protocol_sha256": "35cf5e3585428e683455970563bdd072852469fd03f82cef3b01dad6953c191d",
                "protocol_addendum_sha256": "680d6ed8c6561f03933cac16c231483ce1e1ecdad2b6b50ef5bfdfb3e7784e43",
                "protocol_addendum_2_sha256": "50649287302896b1864f1908d4a22c4e12c455746b684a2fa082c84f893565bd",
                "checkpoint_path": str(checkpoint.resolve()),
                "checkpoint_sha256": training["checkpoint_sha256"],
                "config_hash": config.digest(),
                "training_report_sha256": training["training_report_sha256"],
                "run_record_sha256": training["run_record_sha256"],
                "run_state_sha256_before": training["run_state_sha256"],
                "tasks_source_path": str(tasks_path.resolve()),
                "candidates_source_path": str(candidates_path.resolve()),
                "prepared_source_path": str(prepared.resolve()),
                "control_source_path": str(control_root.resolve()),
                "tasks_sha256": hashes["tasks_sha256"],
                "candidate_index_sha256": candidate_hashes[
                    "candidate_index_sha256"
                ],
                "candidate_sha256": candidate_hashes["candidate_sha256"],
                "outcomes_sha256": candidate_hashes["outcomes_sha256"],
                "horizon_index_sha256": sha256_file(prepared_index_path),
                "horizon_frames_sha256": sha256_file(frames_path),
                "assets_index_sha256": hashes["assets_index_sha256"],
                "task_count": len(task_reports),
                "candidate_count": CANDIDATE_COUNT,
                "selector_pool": "candidate_indices_1_through_63",
                "horizons": list(HORIZONS),
                "optimizer_updates": 0,
                "effective_transform_sha256": None,
                "evaluation_gpu_uuid": gpu_uuid,
                "evaluation_gpu_name": torch.cuda.get_device_name(0),
                "environment": environment_record(),
                "model_parameter_digest_before": original_model_digest,
                "summary": summaries,
                "archived_control_summaries": control_summaries,
                "task_report_sha256": {
                    row["task_id"]: sha256_file(published / f"{row['task_id']}.json")
                    for row in task_reports
                },
                "elapsed_seconds": time.monotonic() - started,
            }
            write_json_new(published / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", choices=tuple(RUN_ARMS), required=True)
    for name in (
        "checkpoint",
        "candidates",
        "tasks",
        "assets",
        "prepared",
        "control-root",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    for name in (
        "checkpoint",
        "candidates",
        "tasks",
        "assets",
        "prepared",
        "control_root",
        "output",
    ):
        setattr(args, name, getattr(args, name).resolve())
    from scripts.encoders.config import RunConfig
    from scripts.encoders.runtime import configure_process

    record = json.loads((args.checkpoint.parent / "run_record.json").read_text())
    configure_process(RunConfig.from_dict(record["config"]))
    report = evaluate(
        run_id=args.run_id,
        checkpoint=args.checkpoint,
        candidates_path=args.candidates,
        tasks_path=args.tasks,
        assets_path=args.assets,
        prepared=args.prepared,
        control_root=args.control_root,
        output=args.output,
        code_revision=args.code_revision,
    )
    print("ENCODER_SELECTOR_COMPLETE", json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
