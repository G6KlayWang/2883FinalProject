"""One fixed LEWM-001 training recipe and its derived update budget."""

import hashlib
import json
import math


UPSTREAM_REVISION = "8edfeb336732b5f3ce7b8b210d0ba370a09e2cac"
UPSTREAM_MODULE_SHA256 = "0b258a9e8dc24c29fcb1e8c50a09ec78b8ea85aeb79e21dd8adf712396646620"
PROTOCOL_SHA256 = "3b2c80f79d24d8f02bbb0ecda385b165bd3be99c95440c7f93a916eaed47e499"
ACTION_NORMALIZER_DIGEST = "7bad008937ab42403551d8b288c3674da60a3e1cad9afb58e29468027677d018"

ROUND_1 = ("A-seed0", "B-seed0", "C-seed0")
ROUND_2 = ("G-seed0", "E-seed0", "D-seed0")
RUN_IDS = ROUND_1 + ROUND_2
EXPECTED_TRAIN_WINDOWS = 383_295
EXPECTED_VALIDATION_WINDOWS = 18_988

RECIPE = {
    "version": 1,
    "feature_dim": 128,
    "history_size": 3,
    "action_dim": 10,
    "architecture": {
        "depth": 6,
        "heads": 16,
        "dim_head": 64,
        "mlp_dim": 2048,
        "dropout": 0.1,
        "emb_dropout": 0.0,
        "action_smoothed_dim": 10,
        "action_mlp_scale": 4,
        "prediction_projection_hidden": 2048,
        "prediction_projection_norm": "BatchNorm1d",
    },
    "data": {
        "sequence_horizon": 3,
        "frameskip": 5,
        "stride": 1,
        "train_split": "train",
        "validation_split": "validation",
        "sampling": "uniform-windows-per-epoch-shuffle-drop-last",
        "train_windows_expected": EXPECTED_TRAIN_WINDOWS,
        "validation_windows_expected": EXPECTED_VALIDATION_WINDOWS,
        "batch_size": 128,
    },
    "optimizer": {
        "name": "AdamW",
        "learning_rate_peak": 5e-5,
        "weight_decay": 1e-3,
        "betas": [0.9, 0.999],
        "epsilon": 1e-8,
        "gradient_clip_norm": 1.0,
    },
    "schedule": {
        "name": "linear-warmup-cosine",
        "warmup_fraction": 0.01,
        "steps_per_epoch": EXPECTED_TRAIN_WINDOWS // 128,
        "epochs": 100,
        "step_interval": "optimizer-update",
        "end_learning_rate": 0.0,
    },
    "precision": {
        "train_autocast": "bfloat16",
        "parameters_optimizer_and_loss": "float32",
        "evaluation": "float32-model-eval",
        "grad_scaler": False,
    },
    "seed": 0,
    "last_batch": "drop-incomplete",
    "checkpoint": {
        "resume_boundary": "epoch",
        "milestone_epochs": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
        "evaluation_checkpoint": "epoch-100.pt",
        "validation_selection": False,
    },
}


def recipe_digest() -> str:
    payload = json.dumps(RECIPE, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def update_budget(train_windows: int) -> dict:
    if type(train_windows) is not int or train_windows < RECIPE["data"]["batch_size"]:
        raise ValueError("Training windows must contain at least one full batch")
    per_epoch = train_windows // RECIPE["data"]["batch_size"]
    if per_epoch != RECIPE["schedule"]["steps_per_epoch"]:
        raise ValueError("Observed LEWM window count differs from the reviewed recipe")
    return {
        "train_windows": train_windows,
        "batch_size": RECIPE["data"]["batch_size"],
        "updates_per_epoch": per_epoch,
        "dropped_windows_per_epoch": train_windows % RECIPE["data"]["batch_size"],
        "epochs": RECIPE["schedule"]["epochs"],
        "total_updates": per_epoch * RECIPE["schedule"]["epochs"],
        "warmup_updates": math.ceil(
            per_epoch * RECIPE["schedule"]["epochs"] * RECIPE["schedule"]["warmup_fraction"]
        ),
    }


def learning_rate_factor(update_index: int, total_updates: int, warmup_updates: int) -> float:
    """Per-update warmup and cosine decay; index is zero-based before update."""
    if type(update_index) is not int or not 0 <= update_index <= total_updates:
        raise ValueError("Update index is outside the fixed LEWM budget")
    if type(warmup_updates) is not int or not 1 <= warmup_updates < total_updates:
        raise ValueError("Warmup must be a positive strict subset of training updates")
    if update_index == total_updates:
        return 0.0
    if update_index < warmup_updates:
        return update_index / warmup_updates
    decay_steps = total_updates - warmup_updates - 1
    if decay_steps <= 0:
        return 0.0
    progress = (update_index - warmup_updates) / decay_steps
    return 0.5 * (1.0 + math.cos(math.pi * progress))
