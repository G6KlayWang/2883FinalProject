"""Visual-only MPC task loop with the executed action history kept aligned."""

import time

import numpy as np
import torch

from scripts.encoders.rng import keyed_seed
from scripts.planning.artifacts import encode_images
from scripts.planning.simulator import reset_prefix, state_errors

PLANNER_SEED = 20261130


def run_task(
    env,
    encoder,
    dataset,
    task,
    initial,
    recorded_actions,
    goal_image,
    solver,
    *,
    device,
    blocks=10,
    progress=None,
    stop_requested=None
):
    """Plan H5, execute only its first block, then append the real observation."""
    frames, history = reset_prefix(env, initial, recorded_actions, task["offset"])
    if not np.array_equal(env._get_obs(), np.asarray(task["start_state"])):
        raise ValueError("Prefix replay differs from frozen task start")
    begin = max(0, len(frames) - 3)
    features = encode_images(encoder, frames[begin:], device=device)
    history = history[begin:]
    goal_feature = encode_images(encoder, [goal_image], device=device)[0]
    goal_state = np.asarray(task["goal_state"])
    low, high = np.asarray(task["_bounds"]["min"]), np.asarray(task["_bounds"]["max"])
    boundaries, replans = [], []
    clipped, components = 0, 0
    previous = None
    started = time.monotonic()
    for replan in range(blocks):
        if stop_requested is not None and stop_requested():
            raise InterruptedError("Stopped at block boundary; preserve partial task")
        if len(history) != len(features) - 1 or not 1 <= len(features) <= 3:
            raise ValueError("Observed feature/action history is not aligned")
        normalized = [
            dataset.normalizer.apply(action).reshape(10) for action in history
        ]
        observed = torch.from_numpy(
            np.asarray(normalized, dtype=np.float32).reshape(-1, 10)
        ).to(device)
        seed = keyed_seed(
            PLANNER_SEED, "lewm-cem-population", task["task_index"], replan
        )
        before = time.monotonic()
        plan, diagnostics = solver(
            features,
            observed,
            goal_feature,
            previous,
            torch.Generator(device="cpu").manual_seed(seed),
        )
        if plan.shape != (5, 10) or not torch.isfinite(plan).all():
            raise FloatingPointError("Solver must return one finite H5 action plan")
        previous = plan.detach().clone()
        raw = dataset.normalizer.inverse(plan[0].detach().cpu().numpy().reshape(5, 2))
        if not np.isfinite(raw).all():
            raise FloatingPointError("Nonfinite decoded action block")
        executed = np.clip(raw, low, high)
        changed = int(np.count_nonzero(executed != raw))
        clipped += changed
        components += executed.size
        diagnostic = {
            **diagnostics,
            "replan": replan,
            "seed": seed,
            "context_features": len(features),
            "context_actions": len(history),
            "raw_action_block": raw.tolist(),
            "executed_action_block": executed.tolist(),
            "normalized_action_plan": previous.cpu().tolist(),
            "clipped_components": changed,
            "inference_seconds": time.monotonic() - before,
        }
        for action in executed:
            env.step(action.astype(np.float64))
        measurement = env._get_obs().copy()
        boundary = {
            **state_errors(measurement, goal_state),
            "block": replan + 1,
            "state": measurement.tolist(),
        }
        boundaries.append(boundary)
        replans.append(diagnostic)
        # Condition the next solve on the action actually executed after clipping.
        history.append(executed.copy())
        features = torch.cat(
            (features, encode_images(encoder, [env.render()], device=device))
        )
        history = history[-2:]
        features = features[-3:]
        if progress is not None:
            progress(
                {
                    "task_id": task["task_id"],
                    "boundary": boundary,
                    "diagnostic": diagnostic,
                }
            )
    best = min(boundaries, key=lambda row: row["native_position_distance"])
    return {
        "task_id": task["task_id"],
        "task_index": task["task_index"],
        "episode_id": task["episode_id"],
        "family_id": task["family_id"],
        "offset": task["offset"],
        "success_any": any(row["native_success"] for row in boundaries),
        "final": boundaries[-1],
        "best": best,
        "boundaries": boundaries,
        "replans": replans,
        "best_rule": "minimum-native4D-position-distance-over10boundaries-earliest-tie",
        "clipped_components": clipped,
        "action_components": components,
        "clip_fraction": clipped / components,
        "task_seconds": time.monotonic() - started,
    }
