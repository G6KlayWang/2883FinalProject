"""Terminal visual-goal guidance adapted from pinned Diffusion Forcing; see DFNOTICE."""

from dataclasses import dataclass
import torch
from scripts.df.diffusion import DiffusionSchedule


@dataclass(frozen=True)
class PlanSamples:
    tokens: torch.Tensor
    terminal_distance: torch.Tensor
    max_gradient_norm: float


def pyramid_levels() -> torch.Tensor:
    """55 rows,54 transitions; every future token decreases exactly50 times."""
    return (50 + torch.arange(5)[None, :] - torch.arange(55)[:, None]).clamp(0, 50)


def guided_step(
    model,
    schedule: DiffusionSchedule,
    tokens: torch.Tensor,
    current: torch.Tensor,
    following: torch.Tensor,
    goal: torch.Tensor,
    *,
    guided: bool
) -> tuple[torch.Tensor, float]:
    original = tokens.detach()
    labels = torch.where(current < 0, 9, current)
    value = torch.where(
        (current < 0)[..., None],
        schedule.sqrt_alpha[labels][..., None] * original,
        original,
    )
    alpha_next = torch.where(
        following < 0,
        torch.ones_like(following, dtype=tokens.dtype),
        schedule.alpha_bar[following.clamp(min=0)],
    )[..., None]
    max_gradient = 0.0
    with torch.enable_grad() if guided else torch.no_grad():
        value = value.detach().requires_grad_(guided)
        x_start = model(value, labels)
        noise = (
            schedule.sqrt_recip[labels][..., None] * value - x_start
        ) / schedule.sqrt_recipm1[labels][..., None]
        if guided:
            returns = -0.5 * (x_start[:, -1, 10:] - goal).square().sum(-1)
            gradient = -torch.autograd.grad(returns.sum(), value)[0]
            if not torch.isfinite(gradient).all():
                raise FloatingPointError("Nonfinite planning guidance gradient")
            max_gradient = float(gradient.detach().norm(dim=-1).max())
            # Recipev2: avoid highest-level amplification with the actual plain path.
            apply_guidance = (current != 999)[..., None]
            noise = torch.where(
                apply_guidance, noise + (1 - alpha_next).sqrt() * gradient, noise
            )
            # Lower levels retain upstream's adjusted-noise reconstruction.
            guided_x_start = (
                schedule.sqrt_recip[labels][..., None] * value
                - schedule.sqrt_recipm1[labels][..., None] * noise
            )
            x_start = torch.where(apply_guidance, guided_x_start, x_start)
        updated = alpha_next.sqrt() * x_start + (1 - alpha_next).sqrt() * noise
        updated = torch.where((current == following)[..., None], original, updated)
    if not torch.isfinite(updated).all():
        raise FloatingPointError("Nonfinite guided diffusion plan")
    return updated.detach(), max_gradient


def sample_plan(
    model,
    schedule: DiffusionSchedule,
    context: torch.Tensor,
    goal: torch.Tensor,
    *,
    generator: torch.Generator,
    candidates: int = 16,
    guided: bool = True
) -> PlanSamples:
    """Only observed context and goal enter; future actions/features are joint noise."""
    if context.ndim != 2 or context.shape[1] != 138 or not 1 <= len(context) <= 5:
        raise ValueError("Planner requires1..5 observed138D context tokens")
    if (
        goal.shape != (128,)
        or candidates < 1
        or schedule.timesteps != 1000
        or schedule.sampling_steps != 50
    ):
        raise ValueError(
            "Frozen planner requires128D goal and1000/50 diffusion schedule"
        )
    if not torch.isfinite(context).all() or not torch.isfinite(goal).all():
        raise ValueError("Planner context/goal must be finite")
    initial = (
        torch.randn((candidates, 5, 138), generator=generator)
        .clamp(-20, 20)
        .to(context.device)
    )
    observed = context[None].expand(candidates, -1, -1)
    tokens = torch.cat((observed, initial), dim=1)
    levels = pyramid_levels().to(context.device)
    mapping = torch.linspace(-1, 999, 51, device=context.device).long()
    clean = torch.full(
        (candidates, len(context)), -1, device=context.device, dtype=torch.long
    )
    maximum = 0.0
    for row in range(len(levels) - 1):
        current = torch.cat(
            (clean, mapping[levels[row]][None].expand(candidates, -1)), dim=1
        )
        following = torch.cat(
            (clean, mapping[levels[row + 1]][None].expand(candidates, -1)), dim=1
        )
        tokens, gradient = guided_step(
            model, schedule, tokens, current, following, goal, guided=guided
        )
        maximum = max(maximum, gradient)
    future = tokens[:, len(context) :]
    distances = (future[:, -1, 10:] - goal).square().sum(-1)
    if not torch.isfinite(distances).all():
        raise FloatingPointError("Nonfinite terminal visual-goal distance")
    return PlanSamples(future, distances, maximum)
