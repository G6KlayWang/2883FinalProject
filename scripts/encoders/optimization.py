import math
import torch
from torch import nn
from types import SimpleNamespace as OptimizerConfig


def learning_rate_at(update: int, settings: OptimizerConfig) -> float:
    """One-based used-update LR:1%=first, peak=warmup end, final=last update."""
    if not 1 <= update <= settings.max_updates:
        raise ValueError("LR update outside fixed budget")
    if update <= settings.warmup_updates:
        fraction = (
            (update - 1) / (settings.warmup_updates - 1)
            if settings.warmup_updates > 1
            else 1.0
        )
        return settings.peak_lr * (0.01 + 0.99 * fraction)
    fraction = (update - settings.warmup_updates) / (
        settings.max_updates - settings.warmup_updates
    )
    return settings.final_lr + 0.5 * (settings.peak_lr - settings.final_lr) * (
        1 + math.cos(math.pi * fraction)
    )


def make_optimizer(model: nn.Module, settings: OptimizerConfig) -> torch.optim.AdamW:
    decay_ids = {
        id(module.weight)
        for module in model.modules()
        if isinstance(module, (nn.Conv2d, nn.Linear))
    }
    decayed, excluded = [], []
    for parameter in model.parameters():
        if parameter.requires_grad:
            (decayed if id(parameter) in decay_ids else excluded).append(parameter)
    return torch.optim.AdamW(
        [
            {"params": decayed, "weight_decay": settings.weight_decay},
            {"params": excluded, "weight_decay": 0.0},
        ],
        lr=settings.peak_lr,
        betas=tuple(settings.betas),
        eps=settings.epsilon,
        foreach=False,
    )
