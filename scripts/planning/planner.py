"""Image/history-only receding-horizon inference with shared fixed budgets."""

import time
import numpy as np
import torch
from scripts.encoders.rng import keyed_seed
from scripts.planning.artifacts import encode_images
from scripts.planning.sampler import sample_plan
from scripts.planning.simulator import reset_prefix, state_errors


def context_tokens(
    features: torch.Tensor, blocks: list[np.ndarray], normalizer
) -> torch.Tensor:
    if (
        features.ndim != 2
        or features.shape[1] != 128
        or not len(features)
        or len(blocks) != len(features) - 1
    ):
        raise ValueError(
            "Context requires observed128D frames joined by five2D actions"
        )
    first = max(0, len(features) - 5)
    result = torch.zeros(
        len(features) - first, 138, device=features.device, dtype=torch.float32
    )
    result[:, 10:] = features[first:]
    for row, index in enumerate(range(first + 1, len(features)), start=1):
        values = normalizer.apply(np.asarray(blocks[index - 1]))
        if values.shape != (5, 2):
            raise ValueError("Each context transition must contain five2D actions")
        result[row, :10] = torch.from_numpy(values.reshape(10)).to(features.device)
    return result


def run_task(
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
    pilot: bool,
    progress=None,
    stop_requested=None
) -> dict:
    frames, blocks = reset_prefix(env, initial, recorded_actions, task["offset"])
    start = env._get_obs().copy()
    if not np.array_equal(start, np.asarray(task["start_state"])):
        raise ValueError("Prefix replay no longer reproduces frozen task start")
    goal = np.asarray(task["goal_state"])
    # Only the retained visual context is encoded; no hidden simulator state enters.
    history_start = max(0, len(frames) - 5)
    features = encode_images(encoder, frames[history_start:], device=device)
    blocks = blocks[history_start:]
    target = encode_images(encoder, [goal_image], device=device)[0]
    bounds = task["_bounds"]
    low, high = np.asarray(bounds["min"]), np.asarray(bounds["max"])
    boundaries, diagnostics, clipped, components = [], [], 0, 0
    began = time.monotonic()
    for replan in range(config.blocks):
        if stop_requested is not None and stop_requested():
            raise InterruptedError(
                "Planning stopped at block boundary; preserve partial episode"
            )
        context = context_tokens(features, blocks, dataset.normalizer)
        seed = keyed_seed(config.planner_seed, "planning", task["task_index"], replan)
        generator = torch.Generator().manual_seed(seed)
        before = time.monotonic()
        samples = sample_plan(
            model,
            schedule,
            context,
            target,
            generator=generator,
            candidates=config.candidates,
        )
        index = int(samples.terminal_distance.argmin())
        block = samples.tokens[index, 0, :10].cpu().numpy().reshape(5, 2)
        raw = dataset.normalizer.inverse(block)
        if not np.isfinite(raw).all():
            raise FloatingPointError("Nonfinite decoded action block")
        bounded = np.clip(raw, low, high)
        clipped += int(np.count_nonzero(raw != bounded))
        components += raw.size
        row = {
            "replan": replan,
            "noise_seed": seed,
            "terminal_distance_selected": float(samples.terminal_distance[index]),
            "terminal_distance_mean": float(samples.terminal_distance.mean()),
            "max_gradient_norm": samples.max_gradient_norm,
            "clipped_components": int(np.count_nonzero(raw != bounded)),
            "raw_action_block": raw.tolist(),
            "executed_action_block": bounded.tolist(),
        }
        if pilot and replan == 0:
            plain = sample_plan(
                model,
                schedule,
                context,
                target,
                generator=torch.Generator().manual_seed(seed),
                candidates=config.candidates,
                guided=False,
            )
            row.update(
                unguided_terminal_distance_min=float(plain.terminal_distance.min()),
                unguided_terminal_distance_mean=float(plain.terminal_distance.mean()),
                same_noise_max_sample_difference=float(
                    (samples.tokens - plain.tokens).abs().max()
                ),
            )
        row["inference_seconds"] = time.monotonic() - before
        diagnostics.append(row)
        for action in bounded:
            env.step(action.astype(np.float64))
        measurement = env._get_obs().copy()
        boundary = state_errors(measurement, goal)
        boundary["block"] = replan + 1
        boundary["native_position_distance"] = float(
            np.linalg.norm(measurement[:4] - goal[:4])
        )
        boundary["native_state_distance"] = float(np.linalg.norm(measurement - goal))
        boundaries.append(boundary)
        blocks.append(bounded.copy())
        features = torch.cat(
            (features, encode_images(encoder, [env.render()], device=device)), dim=0
        )
        if progress is not None:
            progress(
                {"task_id": task["task_id"], "boundary": boundary, "diagnostic": row}
            )
    best = min(boundaries, key=lambda r: r["native_position_distance"])
    return {
        "task_id": task["task_id"],
        "episode_id": task["episode_id"],
        "family_id": task["family_id"],
        "success_any": any(r["native_success"] for r in boundaries),
        "final": boundaries[-1],
        "best": best,
        "best_rule": "minimum-native4D-position-distance-over10boundaries-earliest-tie",
        "boundaries": boundaries,
        "replans": diagnostics,
        "clipped_components": clipped,
        "action_components": components,
        "clip_fraction": clipped / components,
        "task_seconds": time.monotonic() - began,
    }
