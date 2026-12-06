import numpy as np
import torch
from scripts.planning.simulator import state_errors

DRAWS = 8
CANDIDATE_COUNT = 68
RECORDED_CANDIDATE_COUNT = 64
AVERAGE_COUNTS = (2, 4, 8)
HORIZONS = (1, 2, 5)


def variance_split(distances: np.ndarray) -> dict:
    """Return the frozen two-way finite-pool variance decomposition."""
    values = np.asarray(distances, dtype=np.float64)
    if values.shape != (DRAWS, CANDIDATE_COUNT) or not np.isfinite(values).all():
        raise ValueError("Variance input must be finite with shape (8,68)")
    recorded = values[:, :RECORDED_CANDIDATE_COUNT]
    grand = float(recorded.mean())
    candidate_means = recorded.mean(axis=0)
    draw_means = recorded.mean(axis=1)
    residual = recorded - candidate_means[None, :] - draw_means[:, None] + grand
    candidate_variance = float(
        np.square(candidate_means - grand).sum() / (RECORDED_CANDIDATE_COUNT - 1)
    )
    draw_variance = float(np.square(draw_means - grand).sum() / (DRAWS - 1))
    residual_variance = float(
        np.square(residual).sum() / ((DRAWS - 1) * (RECORDED_CANDIDATE_COUNT - 1))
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
                    state_errors(state, horizon_goal)
                    if horizon_goal is not None
                    else None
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
        if (
            not torch.isfinite(mean_distance).all()
            or not torch.isfinite(distance_of_mean).all()
        ):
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
        true_distances = (true_features[horizon] - goal[None, :]).square().sum(-1)
        if (
            not torch.isfinite(distances).all()
            or not torch.isfinite(true_distances).all()
        ):
            raise FloatingPointError(
                f"Nonfinite noise-repeat distances at horizon {horizon}"
            )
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
