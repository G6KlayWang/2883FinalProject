"""Deterministic three-frame sliding autoregressive feature rollout."""

import torch


@torch.no_grad()
def sliding_rollout(
    model,
    initial_features: torch.Tensor,
    observed_actions: torch.Tensor,
    future_actions: torch.Tensor,
) -> torch.Tensor:
    """Predict features after each known action block without future-feature access.

    ``initial_features`` contains two or three real context features.
    ``observed_actions`` contains the outgoing actions between those context
    features (one fewer row). ``future_actions`` starts with the outgoing action
    of the newest real context feature and continues through the forecast.
    """
    if isinstance(model, torch.nn.Module) and model.training:
        raise ValueError(
            "LeWM rollout requires model.eval() so BatchNorm/dropout are frozen"
        )
    if initial_features.ndim != 3 or initial_features.shape[-1] != 128:
        raise ValueError("Initial context must be (batch,1..3,128)")
    if not 1 <= initial_features.shape[1] <= 3:
        raise ValueError("LeWM history is limited to three features")
    batch = initial_features.shape[0]
    if observed_actions.shape != (batch, initial_features.shape[1] - 1, 10):
        raise ValueError("Observed context actions must join adjacent context features")
    if (
        future_actions.ndim != 3
        or future_actions.shape[0] != batch
        or future_actions.shape[2] != 10
    ):
        raise ValueError("Future action blocks must be (batch,horizon,10)")
    if future_actions.shape[1] < 1:
        raise ValueError("At least one future action block is required")

    generated = initial_features
    predictions = []
    for step in range(future_actions.shape[1]):
        available_actions = torch.cat(
            (observed_actions, future_actions[:, : step + 1]), dim=1
        )
        features_context = generated[:, -3:]
        actions_context = available_actions[:, -features_context.shape[1] :]
        next_feature = model(features_context, actions_context)[:, -1]
        predictions.append(next_feature)
        generated = torch.cat((generated, next_feature[:, None]), dim=1)
    return torch.stack(predictions, dim=1)
