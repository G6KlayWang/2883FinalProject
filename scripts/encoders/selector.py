import numpy as np
from scripts.encoders.goal_metrics import average_ranks, _spearman as spearman

CANDIDATE_COUNT = 68
DISTRACTOR_START = 1
DISTRACTOR_STOP = 64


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
