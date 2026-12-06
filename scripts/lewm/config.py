import math
import json
from pathlib import Path

RECIPE = json.loads(
    (Path(__file__).resolve().parents[2] / "configs/lewm.json").read_text()
)
RUN_IDS = tuple(arm + "-seed0" for arm in "ABCDEG")


def learning_rate_factor(
    update_index: int, total_updates: int, warmup_updates: int
) -> float:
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
