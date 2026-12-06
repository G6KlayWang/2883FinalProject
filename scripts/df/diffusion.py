"""Pinned475e0bc cosine/x0/minSNR diffusion and action-conditioned DDIM validation."""

import math
import torch
from torch import nn


class DiffusionSchedule(nn.Module):
    def __init__(self, *, timesteps: int = 1000, sampling_steps: int = 50):
        super().__init__()
        if not 1 <= sampling_steps <= timesteps:
            raise ValueError("Sampling steps must fit diffusion levels")
        self.timesteps, self.sampling_steps = timesteps, sampling_steps
        time = (
            torch.linspace(0, timesteps, timesteps + 1, dtype=torch.float64) / timesteps
        )
        cumulative = torch.cos((time + 0.008) / 1.008 * math.pi * 0.5).square()
        cumulative = cumulative / cumulative[0]
        beta = (1 - cumulative[1:] / cumulative[:-1]).clamp(0, 0.999)
        alpha_bar = (1 - beta).cumprod(0)
        for name, value in {
            "alpha_bar": alpha_bar,
            "sqrt_alpha": alpha_bar.sqrt(),
            "sqrt_one_minus": (1 - alpha_bar).sqrt(),
            "sqrt_recip": (1 / alpha_bar).sqrt(),
            "sqrt_recipm1": (1 / alpha_bar - 1).sqrt(),
            "loss_weight": (alpha_bar / (1 - alpha_bar)).clamp(max=5),
        }.items():
            self.register_buffer(name, value.float())

    def corrupt(
        self, clean: torch.Tensor, levels: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        return self.sqrt_alpha[levels][..., None] * clean + self.sqrt_one_minus[levels][
            ..., None
        ] * noise.clamp(-20, 20)

    def loss(
        self, prediction: torch.Tensor, clean: torch.Tensor, levels: torch.Tensor
    ) -> dict:
        errors = (prediction - clean).square()
        weights = self.loss_weight[levels]
        action = (weights * errors[..., :10].mean(-1)).mean()
        feature = (weights * errors[..., 10:].mean(-1)).mean()
        return {"action": action, "feature": feature, "total": action + feature}


def noise_batch(
    clean: torch.Tensor,
    schedule: DiffusionSchedule,
    level_generator: torch.Generator,
    noise_generator: torch.Generator,
) -> tuple:
    levels = torch.randint(
        schedule.timesteps, clean.shape[:2], generator=level_generator
    ).to(clean.device)
    noise = (
        torch.randn(clean.shape, generator=noise_generator, dtype=torch.float32)
        .to(clean.device)
        .clamp(-20, 20)
    )
    return schedule.corrupt(clean, levels, noise), levels


@torch.no_grad()
def sample_action_conditioned(
    model: nn.Module,
    schedule: DiffusionSchedule,
    truth: torch.Tensor,
    *,
    generator: torch.Generator,
    stabilization_level: int = 10
) -> torch.Tensor:
    """Two clean context tokens; generate eight features, given the real actions.

    No future ground-truth feature is exposed to a model call. The independent CPU
    generator is caller-owned and never advances training/global RNG streams.
    """
    if truth.ndim != 3 or truth.shape[1:] != (10, 138):
        raise ValueError("Prediction protocol requires ten138D tokens")
    if not 1 <= stabilization_level <= schedule.timesteps:
        raise ValueError("Invalid stabilization level")
    device = truth.device
    output = torch.empty_like(truth)
    output[:, :2] = truth[:, :2]
    indices = (
        torch.linspace(-1, schedule.timesteps - 1, schedule.sampling_steps + 1)
        .long()
        .flip(0)
        .tolist()
    )
    context_level = stabilization_level - 1
    for token in range(2, 10):
        current = (
            torch.randn((len(truth), 138), generator=generator)
            .to(device)
            .clamp(-20, 20)
        )
        action_noise = (
            torch.randn((len(truth), 10), generator=generator).to(device).clamp(-20, 20)
        )
        for level, next_level in zip(indices[:-1], indices[1:]):
            alpha = schedule.alpha_bar[level]
            current[:, :10] = (
                schedule.sqrt_alpha[level] * truth[:, token, :10]
                + schedule.sqrt_one_minus[level] * action_noise
            )
            # Upstream stabilization: scale clean context deterministically and label9.
            context = output[:, :token] * schedule.sqrt_alpha[context_level]
            inputs = torch.cat((context, current[:, None]), dim=1)
            levels = torch.full(
                inputs.shape[:2], context_level, dtype=torch.long, device=device
            )
            levels[:, -1] = level
            x0 = model(inputs, levels)[:, -1]
            epsilon = (
                schedule.sqrt_recip[level] * current - x0
            ) / schedule.sqrt_recipm1[level]
            alpha_next = (
                schedule.alpha_bar[next_level]
                if next_level >= 0
                else torch.ones((), device=device)
            )
            current = alpha_next.sqrt() * x0 + (1 - alpha_next).sqrt() * epsilon
        current[:, :10] = truth[:, token, :10]
        output[:, token] = current
    return output
