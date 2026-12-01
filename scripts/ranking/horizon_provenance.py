"""Provenance checks shared by the frozen short-horizon ranking tools."""

from pathlib import Path
import json
import subprocess

import numpy as np

BASE_REVISION = "d8b05a88c44ae38d0adfb26f7896da178dbb24a1"
CANDIDATE_REVISION = "8a9c4b0efd182c7a516eccb9c1cda3650d4f74f6"
EXTENSION_TRAINING_REVISION = "82472474de1e62b3ff0b5e754fc1c4777036868a"
ALLOWED_DELTA = {
    "scripts/ranking/horizon_prepare.py",
    "scripts/ranking/horizon_evaluate.py",
    "scripts/ranking/horizon_summarize.py",
    "scripts/ranking/horizon_provenance.py",
    "scripts/df/extension/planning_evaluate.py",
    "scripts/ranking/noise_repeat_evaluate.py",
    "scripts/ranking/noise_repeat_summarize.py",
}


def verify_source(code_revision: str) -> None:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if head != code_revision:
        raise ValueError("Short-horizon evaluator revision differs from HEAD")
    changed = set(
        subprocess.check_output(
            ["git", "diff", "--name-only", BASE_REVISION + "...HEAD"],
            text=True,
        ).splitlines()
    )
    if changed != ALLOWED_DELTA:
        raise ValueError("Short-horizon source delta differs from the reviewed files")
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise ValueError("Short-horizon evaluation requires a clean checkout")


def t_moved_tasks(
    states: np.ndarray, threshold_px: float = 1.0
) -> dict[str, list[int]]:
    if states.shape != (54, 68, 6, 7):
        raise ValueError("Frozen ranking states must have shape (54,68,6,7)")
    expert_block_states = states[:, 0]
    start = expert_block_states[:, 0, 2:4].astype(np.float64)
    by_horizon = {}
    for horizon in (1, 2):
        end = expert_block_states[:, horizon, 2:4].astype(np.float64)
        moved = np.linalg.norm(end - start, axis=1) > threshold_px
        by_horizon[str(horizon)] = np.flatnonzero(moved).astype(int).tolist()
    expected = {"1": 22, "2": 29}
    actual = {key: len(value) for key, value in by_horizon.items()}
    if actual != expected:
        raise ValueError(f"T-moved archive counts differ from frozen facts: {actual}")
    return by_horizon


def load_frozen_candidate_inputs(candidates: Path, tasks: Path, assets: Path):
    from scripts.data.file_io import sha256_file
    from scripts.planning.simulator import PIN

    index_path = candidates / "index.json"
    candidate_path = candidates / "candidates.json"
    index = json.loads(index_path.read_text())
    outcomes_path = candidates / index["outcomes_file"]
    if (
        index.get("status") != "completed"
        or index.get("code_revision") != CANDIDATE_REVISION
        or index.get("candidate_sha256") != sha256_file(candidate_path)
        or index.get("outcomes_sha256") != sha256_file(outcomes_path)
        or index.get("simulator") != PIN
        or index.get("tasks_sha256") != sha256_file(tasks)
        or index.get("assets_index_sha256") != sha256_file(assets)
        or Path(index["tasks_source_path"]).resolve() != tasks.resolve()
    ):
        raise ValueError("Frozen RANKING-001 candidate identity mismatch")
    candidate_record = json.loads(candidate_path.read_text())
    outcomes_archive = np.load(outcomes_path, allow_pickle=False)
    outcomes = {name: outcomes_archive[name] for name in ("states", "terminal_images")}
    return (
        index,
        candidate_record,
        outcomes,
        {
            "candidate_index_sha256": sha256_file(index_path),
            "candidate_sha256": sha256_file(candidate_path),
            "outcomes_sha256": sha256_file(outcomes_path),
        },
    )


def validate_checkpoint_provenance(
    *,
    run_id: str,
    checkpoint: Path,
    df_config,
    assets_sha256: str,
):
    """Load through the original 50k or extension 200k verifier."""
    if checkpoint.name == "step-050000.pt":
        from scripts.planning.artifacts import load_final_model

        model, training = load_final_model(
            checkpoint,
            df_config,
            run_id=run_id,
            assets_sha256=assets_sha256,
            device="cuda:0",
        )
        return model, {
            "kind": "final-50000",
            "update": 50_000,
            "training_revision": training["training_revision"],
            "checkpoint_sha256": training["checkpoint_sha256"],
            "recipe_digest": training["training_identity"]["recipe"],
            "training": training,
        }
    if checkpoint.name == "step-200000.pt" and run_id.endswith("-seed0"):
        from scripts.df.extension.continuation import (
            ExtensionConfig,
            validate_extension_checkpoint,
        )

        from scripts.df.extension.provenance import (
            validate_split_compatible_dataset_identity,
        )
        from scripts.df.model import CausalTransformer

        config = ExtensionConfig(df_config)
        state, identity = validate_extension_checkpoint(
            checkpoint,
            run_id=run_id,
            code_revision=EXTENSION_TRAINING_REVISION,
            assets_sha256=assets_sha256,
            config=config,
        )
        model = CausalTransformer(
            width=df_config.width,
            layers=df_config.layers,
            heads=df_config.heads,
            feedforward=df_config.feedforward,
        ).to("cuda:0")
        model.load_state_dict(state["model"])
        model.eval().requires_grad_(False)
        return model, {
            "kind": "extension-200000",
            "update": identity["update"],
            "training_revision": EXTENSION_TRAINING_REVISION,
            "checkpoint_sha256": identity["checkpoint_sha256"],
            "recipe_digest": state["identity"]["recipe"],
            "extension_identity": identity,
            "checkpoint_state": state,
            "validate_dataset_identity": validate_split_compatible_dataset_identity,
        }
    raise ValueError("Expected final step-050000 or seed-0 step-200000 checkpoint")
