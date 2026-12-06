"""Batched CEM following the pinned stable-worldmodel solver's update rule.

Adaptation: CPU keyed NumPy populations, stable ties, and the project's LEWM
feature rollout replace upstream global torch RNG/world-model interfaces.
"""

import numpy as np
import torch

from scripts.lewm.rollout import sliding_rollout


def population_noise(seed):
    values = np.random.default_rng(seed).standard_normal((30, 300, 5, 10))
    return torch.from_numpy(values.astype(np.float32))


def warm_start(previous, *, device):
    if previous is None:
        return torch.zeros((5, 10), device=device, dtype=torch.float32)
    if previous.shape != (5, 10) or not torch.isfinite(previous).all():
        raise ValueError("Warm-start requires finite normalized H5 plan")
    return torch.cat((previous[1:].to(device), torch.zeros((1, 10), device=device)))


@torch.inference_mode()
def optimize(cost, noise, initial_mean):
    if noise.shape != (30, 300, 5, 10) or initial_mean.shape != (5, 10):
        raise ValueError("CEM uses the fixed30x300 H5 population")
    mean = initial_mean.clone()
    std = torch.ones_like(mean)
    noise = noise.to(device=mean.device, dtype=torch.float32)
    initial_cost = None
    for iteration in range(30):
        candidates = mean[None] + std[None] * noise[iteration]
        candidates[0] = mean
        costs = cost(candidates)
        if costs.shape != (300,) or not torch.isfinite(costs).all():
            raise FloatingPointError("Nonfinite or invalid CEM candidate costs")
        if iteration == 0:
            initial_cost = float(costs[0])
        indices = torch.argsort(costs, stable=True)[:30]
        elite = candidates[indices]
        mean = elite.mean(dim=0)
        std = elite.std(dim=0, correction=1)
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
            raise FloatingPointError("Nonfinite CEM action distribution")
    final_cost = cost(mean[None])
    if final_cost.shape != (1,) or not torch.isfinite(final_cost).all():
        raise FloatingPointError("Nonfinite final mean cost")
    return mean, {
        "initial_mean_cost": initial_cost,
        "final_elite_cost_mean": float(costs[indices].mean()),
        "final_mean_cost": float(final_cost[0]),
    }


class Solver:
    def __init__(self, model):
        if model.training or any(p.dtype != torch.float32 for p in model.parameters()):
            raise ValueError("CEM requires the frozen FP32 model.eval predictor")
        self.model = model

    @torch.inference_mode()
    def cost(self, features, observed, target, actions):
        if self.model.training:
            raise ValueError("Evaluation mode changed")
        count = len(actions)
        predicted = sliding_rollout(
            self.model,
            features[None].expand(count, -1, -1),
            observed[None].expand(count, -1, -1),
            actions,
        )
        result = (predicted[:, -1] - target[None]).square().sum(-1)
        if not torch.isfinite(result).all():
            raise FloatingPointError("Nonfinite terminal feature distance")
        return result

    def __call__(self, features, observed, target, previous, generator):
        def cost(actions):
            return self.cost(features, observed, target, actions)

        return optimize(
            cost,
            population_noise(generator.initial_seed()),
            warm_start(previous, device=features.device),
        )
