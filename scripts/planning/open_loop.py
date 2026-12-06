"""Execute one imagined five-block plan in full, without replanning."""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from scripts.common import (
    add_data_arguments,
    dataset,
    device_name,
    load_encoder,
    load_predictor,
    validate_representation,
)
from scripts.data.file_io import write_json_new
from scripts.encoders.rng import keyed_seed
from scripts.df.diffusion import DiffusionSchedule
from scripts.lewm.rollout import sliding_rollout
from scripts.lewm.planning.cem import Solver
from scripts.planning.planner import context_tokens
from scripts.planning.sampler import sample_plan
from scripts.planning.artifacts import encode_images
from scripts.planning.simulator import simulator_class, reset_prefix, state_errors
from scripts.planning.tasks import load_tasks, episode_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    for name in (
        "checkpoint",
        "encoder-checkpoint",
        "tasks",
        "simulator-source",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--task-ids", nargs="+")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    device = device_name(args.device)
    windows = dataset(args, "validation", 9)
    model, kind, config, _ = load_predictor(args.checkpoint, device)
    encoder, encoder_config = load_encoder(
        args.encoder_checkpoint, device, args.transform
    )
    validate_representation(windows, encoder_config=encoder_config)
    tasks, bounds = load_tasks(args.tasks, windows.prepared)
    if args.task_ids:
        tasks = [t for t in tasks if t["task_id"] in args.task_ids]
    env = simulator_class(args.simulator_source)(resolution=224, relative=True)
    if kind == "df":
        schedule = DiffusionSchedule(
            timesteps=config.get("timesteps", 1000),
            sampling_steps=config.get("sampling_steps", 50),
        ).to(device)
    else:
        solver = Solver(model)
    args.output.mkdir(parents=True)
    try:
        for task in tasks:
            initial, recorded = episode_data(windows.prepared, task["episode_id"])
            frames, blocks = reset_prefix(env, initial, recorded, task["offset"])
            begin = max(0, len(frames) - (5 if kind == "df" else 3))
            observed = encode_images(encoder, frames[begin:], device=device)
            with Image.open(args.tasks.parent / task["goal_image"]) as image:
                goal = encode_images(
                    encoder, [np.asarray(image.convert("RGB"))], device=device
                )[0]
            previous = np.asarray(
                [
                    windows.normalizer.apply(block).reshape(10)
                    for block in blocks[begin:]
                ],
                dtype=np.float32,
            ).reshape(-1, 10)
            previous = torch.from_numpy(previous).to(device)
            if kind == "df":
                seed = keyed_seed(20261130, "planning", task["task_index"], 0)
                samples = sample_plan(
                    model,
                    schedule,
                    context_tokens(observed, blocks[begin:], windows.normalizer),
                    goal,
                    generator=torch.Generator().manual_seed(seed),
                    candidates=16,
                )
                chosen = int(samples.terminal_distance.argmin())
                plan = samples.tokens[chosen, :, :10]
                predicted = samples.tokens[chosen, :, 10:]
            else:
                seed = keyed_seed(
                    20261130, "lewm-cem-population", task["task_index"], 0
                )
                plan, _ = solver(
                    observed, previous, goal, None, torch.Generator().manual_seed(seed)
                )
                predicted = sliding_rollout(
                    model, observed[None], previous[None], plan[None]
                )[0]
            result = []
            for block in range(5):
                raw = windows.normalizer.inverse(
                    plan[block].detach().cpu().numpy().reshape(5, 2)
                )
                executed = np.clip(raw, bounds["min"], bounds["max"])
                for action in executed:
                    env.step(action.astype(np.float64))
                actual = encode_images(encoder, [env.render()], device=device)[0]
                result.append(
                    {
                        "block": block + 1,
                        "predicted_feature": predicted[block].detach().cpu().tolist(),
                        "executed_feature": actual.cpu().tolist(),
                        "feature_mse": float(
                            (predicted[block] - actual).square().mean()
                        ),
                        "predicted_goal_distance": float(
                            (predicted[block] - goal).square().sum()
                        ),
                        "executed_goal_distance": float((actual - goal).square().sum()),
                        "physical": state_errors(
                            env._get_obs(), np.asarray(task["goal_state"])
                        ),
                        "raw_actions": raw.tolist(),
                        "executed_actions": executed.tolist(),
                        "clipped_components": int(np.count_nonzero(raw != executed)),
                    }
                )
            write_json_new(
                args.output / (task["task_id"] + ".json"),
                {
                    "scope": "open-loop-five-blocks-no-replanning",
                    "task_id": task["task_id"],
                    "seed": seed,
                    "goal_feature": goal.cpu().tolist(),
                    "horizons": result,
                },
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
