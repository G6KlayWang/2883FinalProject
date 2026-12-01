"""Variable-context adapter of the pinned action-conditioned DF sampler."""

import torch


@torch.no_grad()
def sample_known_actions(
    model,
    schedule,
    context: torch.Tensor,
    normalized_actions: torch.Tensor,
    *,
    generator: torch.Generator,
    stabilization_level: int = 10,
) -> torch.Tensor:
    """Sample five future tokens while conditioning on a shared candidate batch.

    `context` contains one task's one-to-five observed tokens. The first token's
    action slot is zero. `normalized_actions` has shape (candidates, 5, 10), where
    each future token contains its known five 2-D raw actions, normalized and
    flattened. Diffusion noise is drawn once per future token and expanded over
    candidates so model scores are paired.
    """
    if context.ndim != 2 or context.shape[1] != 138 or not 1 <= len(context) <= 5:
        raise ValueError("Ranking context must contain1..5 observed138D tokens")
    if normalized_actions.ndim != 3 or normalized_actions.shape[1:] != (5, 10):
        raise ValueError("Ranking actions must have shape (candidates,5,10)")
    if len(normalized_actions) < 1:
        raise ValueError("Ranking requires at least one action candidate")
    if context.device != normalized_actions.device:
        raise ValueError("Context and candidate actions must share a device")
    if (
        schedule.timesteps != 1000
        or schedule.sampling_steps != 50
        or not 1 <= stabilization_level <= schedule.timesteps
    ):
        raise ValueError("Ranking adapter requires the frozen1000/50 schedule")
    if (
        not torch.isfinite(context).all()
        or not torch.isfinite(normalized_actions).all()
    ):
        raise ValueError("Ranking inputs must be finite")
    if torch.count_nonzero(context[0, :10]).item() != 0:
        raise ValueError("The first observed token must have a zero action slot")

    device = context.device
    candidate_count = len(normalized_actions)
    output = torch.empty(
        (candidate_count, len(context) + 5, 138),
        dtype=context.dtype,
        device=device,
    )
    output[:, : len(context)] = context.unsqueeze(0).expand(candidate_count, -1, -1)
    indices = (
        torch.linspace(-1, schedule.timesteps - 1, schedule.sampling_steps + 1)
        .long()
        .flip(0)
        .tolist()
    )
    context_level = stabilization_level - 1

    for future_index in range(5):
        # One row per token, shared by every candidate in this paired comparison.
        current = torch.randn((1, 138), generator=generator).clamp(-20, 20)
        current = current.to(device).expand(candidate_count, -1).clone()
        action_noise = torch.randn((1, 10), generator=generator).clamp(-20, 20)
        action_noise = action_noise.to(device).expand(candidate_count, -1)
        actions = normalized_actions[:, future_index]
        token_index = len(context) + future_index

        for level, next_level in zip(indices[:-1], indices[1:]):
            alpha = schedule.alpha_bar[level]
            current[:, :10] = (
                schedule.sqrt_alpha[level] * actions
                + schedule.sqrt_one_minus[level] * action_noise
            )
            stabilized_context = (
                output[:, :token_index] * schedule.sqrt_alpha[context_level]
            )
            inputs = torch.cat((stabilized_context, current[:, None]), dim=1)
            levels = torch.full(
                inputs.shape[:2],
                context_level,
                dtype=torch.long,
                device=device,
            )
            levels[:, -1] = level
            predicted_clean = model(inputs, levels)[:, -1]
            predicted_noise = (
                schedule.sqrt_recip[level] * current - predicted_clean
            ) / schedule.sqrt_recipm1[level]
            alpha_next = (
                schedule.alpha_bar[next_level]
                if next_level >= 0
                else torch.ones((), device=device)
            )
            current = (
                alpha_next.sqrt() * predicted_clean
                + (1 - alpha_next).sqrt() * predicted_noise
            )

        current[:, :10] = actions
        output[:, token_index] = current

    if not torch.isfinite(output).all():
        raise FloatingPointError("Action-conditioned ranking output is nonfinite")
    return output[:, len(context) :]
