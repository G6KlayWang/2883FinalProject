"""CEM action-sequence scoring and fixed-budget receding-horizon execution."""

import time

import numpy as np
import torch

from scripts.encoders.rng import keyed_seed
from scripts.planning.artifacts import encode_images
from scripts.planning.planner import context_tokens
from scripts.planning.simulator import reset_prefix, state_errors
from scripts.ranking.candidates import SEED
from scripts.ranking.cem.optimizer import (
    ACTION_SEQUENCE_SHAPE,
    CEMResult,
    cem_search,
)
from scripts.ranking.sampling import sample_known_actions


def _shifted_mean(previous_mean: np.ndarray | None) -> np.ndarray:
    if previous_mean is None:
        return np.zeros(ACTION_SEQUENCE_SHAPE, dtype=np.float64)
    if previous_mean.shape != ACTION_SEQUENCE_SHAPE:
        raise ValueError("Warm-start CEM mean must have shape (25,2)")
    shifted = np.zeros(ACTION_SEQUENCE_SHAPE, dtype=np.float64)
    shifted[:-5] = previous_mean[5:]
    return shifted


def score_action_population(
    model,
    schedule,
    context: torch.Tensor,
    goal: torch.Tensor,
    normalized_actions: np.ndarray,
    *,
    sampler_seed: int,
    device: str,
) -> np.ndarray:
    actions = np.asarray(normalized_actions, dtype=np.float32)
    if actions.ndim != 3 or actions.shape[1:] != ACTION_SEQUENCE_SHAPE:
        raise ValueError("CEM action population must have shape (N,25,2)")
    action_tokens = torch.from_numpy(actions.reshape(len(actions), 5, 10)).to(device)
    samples = sample_known_actions(
        model,
        schedule,
        context,
        action_tokens,
        generator=torch.Generator(device="cpu").manual_seed(sampler_seed),
        stabilization_level=10,
    )
    distances = (samples[:, -1, 10:] - goal[None]).square().sum(-1)
    if not torch.isfinite(distances).all():
        raise FloatingPointError("CEM terminal feature distances are nonfinite")
    return distances.cpu().numpy().astype(np.float64)


def run_cem_task(
    env,
    model,
    schedule,
    encoder,
    dataset,
    task: dict,
    initial: np.ndarray,
    recorded_actions: np.ndarray,
    goal_image: np.ndarray,
    config,
    *,
    device: str,
    check_resources,
    resource_path,
    progress=None,
    stop_requested=None,
) -> dict:
    frames, history_blocks = reset_prefix(
        env, initial, recorded_actions, task["offset"]
    )
    if not np.array_equal(env._get_obs(), np.asarray(task["start_state"])):
        raise ValueError("CEM prefix replay differs from frozen task start")
    history_start = max(0, len(frames) - 5)
    features = encode_images(encoder, frames[history_start:], device=device)
    history_blocks = history_blocks[history_start:]
    goal = encode_images(encoder, [goal_image], device=device)[0]
    bounds = task["_bounds"]
    low, high = np.asarray(bounds["min"], dtype=np.float64), np.asarray(
        bounds["max"], dtype=np.float64
    )
    if low.shape != (2,) or high.shape != (2,) or not (low < high).all():
        raise ValueError("CEM clipping bounds must bind the shared train range")

    boundaries, iterations, clipped, action_components = [], [], 0, 0
    previous_mean = None
    began = time.monotonic()
    for replan in range(config.blocks):
        if stop_requested is not None and stop_requested():
            raise InterruptedError("CEM stopped at a block boundary")
        check_resources(resource_path)
        context = context_tokens(features, history_blocks, dataset.normalizer)
        population_seed = keyed_seed(SEED, "cem-population", task["task_index"], replan)
        sampler_seed = keyed_seed(SEED, "cem-sampler", task["task_index"], replan)
        began_search = time.monotonic()

        def score(candidates):
            return score_action_population(
                model,
                schedule,
                context,
                goal,
                candidates,
                sampler_seed=sampler_seed,
                device=device,
            )

        result: CEMResult = cem_search(
            score,
            generator=np.random.default_rng(population_seed),
            initial_mean=_shifted_mean(previous_mean),
            initial_std=np.ones(ACTION_SEQUENCE_SHAPE, dtype=np.float64),
        )
        previous_mean = result.mean.copy()
        search_seconds = time.monotonic() - began_search
        raw_action_block = dataset.normalizer.inverse(result.mean[:5])
        if not np.isfinite(raw_action_block).all():
            raise FloatingPointError("CEM decoded nonfinite action block")
        executed_action_block = np.clip(raw_action_block, low, high)
        clipped_now = int(np.count_nonzero(raw_action_block != executed_action_block))
        clipped += clipped_now
        action_components += int(raw_action_block.size)
        diagnostic = {
            "replan": replan,
            "population_seed": population_seed,
            "sampler_seed": sampler_seed,
            "population": 256,
            "iterations": 4,
            "elites": 32,
            "iteration_best_terminal_distances": list(result.iteration_best_scores),
            "final_mean_normalized": result.mean.tolist(),
            "final_std_normalized": result.std.tolist(),
            "raw_action_block": raw_action_block.tolist(),
            "executed_action_block": executed_action_block.tolist(),
            "clipped_components": clipped_now,
            "action_components": int(raw_action_block.size),
            "search_seconds": search_seconds,
        }
        for action in executed_action_block:
            env.step(action.astype(np.float64))
        measurement = env._get_obs().copy()
        boundary = state_errors(measurement, np.asarray(task["goal_state"]))
        boundary["block"] = replan + 1
        boundary["native_position_distance"] = float(
            np.linalg.norm(measurement[:4] - task["goal_state"][:4])
        )
        boundary["native_state_distance"] = float(
            np.linalg.norm(measurement - task["goal_state"])
        )
        boundaries.append(boundary)
        iterations.append(diagnostic)
        history_blocks.append(executed_action_block.copy())
        observation = encode_images(encoder, [env.render()], device=device)
        features = torch.cat((features, observation), dim=0)
        if progress is not None:
            progress(
                {
                    "task_id": task["task_id"],
                    "boundary": boundary,
                    "replan": diagnostic,
                }
            )

    best = min(boundaries, key=lambda row: row["native_position_distance"])
    return {
        "task_id": task["task_id"],
        "episode_id": task["episode_id"],
        "family_id": task["family_id"],
        "success_any": any(row["native_success"] for row in boundaries),
        "final": boundaries[-1],
        "best": best,
        "best_rule": "minimum-native4D-position-distance-over10boundaries-earliest-tie",
        "boundaries": boundaries,
        "replans": iterations,
        "clipped_components": clipped,
        "action_components": action_components,
        "clip_fraction": clipped / action_components,
        "task_seconds": time.monotonic() - began,
        "updates": 0,
    }
