"""Deterministic action candidate construction for validation-only ranking."""

import json

import numpy as np

from scripts.encoders.rng import keyed_seed


SEED = 20261130
NOISE_SCALES = (0.1, 0.3, 1.0)


def _valid_actions(value: np.ndarray, *, label: str) -> np.ndarray:
    actions = np.asarray(value, dtype=np.float64)
    if actions.shape != (25, 2) or not np.isfinite(actions).all():
        raise ValueError(f"{label} actions must be finite with shape (25,2)")
    return actions


def _outside_count(actions: np.ndarray, low: np.ndarray, high: np.ndarray) -> int:
    return int(np.count_nonzero((actions < low) | (actions > high)))


def build_candidate_manifest(
    tasks: list[dict],
    validation_episode_ids: list[int],
    actions_by_episode: dict[int, np.ndarray],
    *,
    action_std: list[float] | np.ndarray,
    bounds: dict,
    seed: int = SEED,
) -> dict:
    """Build the fixed 68 raw-action candidates for each matched task."""
    std = np.asarray(action_std, dtype=np.float64)
    low, high = np.asarray(bounds["min"], dtype=np.float64), np.asarray(
        bounds["max"], dtype=np.float64
    )
    if (
        std.shape != (2,)
        or low.shape != (2,)
        or high.shape != (2,)
        or not np.isfinite([std, low, high]).all()
        or (std <= 0).any()
        or not (low < high).all()
        or not tasks
        or len(validation_episode_ids) != len(set(validation_episode_ids))
    ):
        raise ValueError("Invalid action scale, bounds, or task population")

    task_records = []
    task_ids, task_indices = set(), set()
    validation_ids = sorted(validation_episode_ids)
    for task in tasks:
        task_id, task_index, expert_episode = (
            task["task_id"],
            task["task_index"],
            task["episode_id"],
        )
        if task_id in task_ids or task_index in task_indices:
            raise ValueError("Duplicate task identity in candidate population")
        if expert_episode not in validation_ids:
            raise ValueError("Expert episode must belong to validation split")
        expert_actions = np.asarray(
            actions_by_episode[expert_episode], dtype=np.float64
        )
        offset = task["offset"]
        if (
            type(offset) is not int
            or offset < 0
            or offset % 5
            or offset + 25 > len(expert_actions)
        ):
            raise ValueError("Task offset does not identify 25 expert actions")
        expert = _valid_actions(expert_actions[offset : offset + 25], label="Expert")
        candidates = [
            {
                "label": "E",
                "episode_id": expert_episode,
                "offset": offset,
                "actions": expert.tolist(),
                "proposed_actions": expert.tolist(),
                "outside_train_components": _outside_count(expert, low, high),
                "clipped_components": 0,
            }
        ]

        distractor_ids = [eid for eid in validation_ids if eid != expert_episode]
        if len(distractor_ids) < 63:
            raise ValueError("At least 63 other validation episodes are required")
        distractor_rng = np.random.default_rng(
            keyed_seed(seed, "ranking-distractors", task_index)
        )
        selected_ids = distractor_rng.choice(
            distractor_ids, size=63, replace=False
        ).tolist()
        for episode_id in selected_ids:
            episode_actions = np.asarray(
                actions_by_episode[episode_id], dtype=np.float64
            )
            offsets = np.arange(0, len(episode_actions) - 24, 5, dtype=np.int64)
            if not len(offsets):
                raise ValueError(
                    f"Validation episode {episode_id} has no 25-action segment"
                )
            segment_offset = int(distractor_rng.choice(offsets))
            segment = _valid_actions(
                episode_actions[segment_offset : segment_offset + 25],
                label="Distractor",
            )
            candidates.append(
                {
                    "label": "D",
                    "episode_id": episode_id,
                    "offset": segment_offset,
                    "actions": segment.tolist(),
                    "proposed_actions": segment.tolist(),
                    "outside_train_components": _outside_count(segment, low, high),
                    "clipped_components": 0,
                }
            )

        noise = np.random.default_rng(
            keyed_seed(seed, "ranking-noise", task_index)
        ).standard_normal((25, 2))
        for scale in NOISE_SCALES:
            proposed = expert + scale * std * noise
            executed = np.clip(proposed, low, high)
            candidates.append(
                {
                    "label": f"N-{scale:.1f}",
                    "episode_id": expert_episode,
                    "offset": offset,
                    "actions": executed.tolist(),
                    "proposed_actions": proposed.tolist(),
                    "outside_train_components": _outside_count(proposed, low, high),
                    "clipped_components": int(np.count_nonzero(proposed != executed)),
                }
            )
        hold = np.zeros((25, 2), dtype=np.float64)
        candidates.append(
            {
                "label": "H",
                "episode_id": expert_episode,
                "offset": offset,
                "actions": hold.tolist(),
                "proposed_actions": hold.tolist(),
                "outside_train_components": _outside_count(hold, low, high),
                "clipped_components": 0,
            }
        )
        if len(candidates) != 68:
            raise ValueError("Candidate set must contain exactly 68 sequences")
        task_records.append(
            {
                "task_id": task_id,
                "task_index": task_index,
                "expert_episode_id": expert_episode,
                "expert_offset": offset,
                "candidates": candidates,
            }
        )
        task_ids.add(task_id)
        task_indices.add(task_index)

    return {
        "version": 1,
        "seed": seed,
        "candidate_order": ["E", "D x 63", "N-0.1", "N-0.3", "N-1.0", "H"],
        "action_std_train": std.tolist(),
        "action_bounds_train": {"min": low.tolist(), "max": high.tolist()},
        "noise_epsilon": "one keyed standard-normal (25,2) draw shared by all three scales",
        "tasks": task_records,
    }


def candidate_bytes(record: dict) -> bytes:
    """Canonical JSON bytes suitable for an immutable candidate-set digest."""
    return (
        json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode()
