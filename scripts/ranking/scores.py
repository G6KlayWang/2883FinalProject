import numpy as np
import torch
from scripts.encoders.goal_metrics import average_ranks
from scripts.planning.simulator import state_errors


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
