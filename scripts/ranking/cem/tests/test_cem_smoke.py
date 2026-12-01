import numpy as np
import torch

from scripts.df.diffusion import DiffusionSchedule
from scripts.ranking.cem.optimizer import cem_search
from scripts.ranking.sampling import sample_known_actions


class TinyDenoiser(torch.nn.Module):
    def forward(self, tokens, levels):
        return tokens * 0.125 + levels[..., None].to(tokens.dtype) * 0.0001


def test_cem_tiny_model_smoke_is_finite_shaped_and_seeded():
    model = TinyDenoiser().eval()
    schedule = DiffusionSchedule()
    context = torch.zeros((1, 138), dtype=torch.float32)
    context[:, 10:] = 0.25
    goal = torch.full((128,), 0.5)
    calls = []

    def score(actions):
        calls.append(actions.shape)
        action_tokens = torch.from_numpy(actions.astype(np.float32)).reshape(
            len(actions), 5, 10
        )
        prediction = sample_known_actions(
            model,
            schedule,
            context,
            action_tokens,
            generator=torch.Generator().manual_seed(415),
        )
        return (prediction[:, -1, 10:] - goal).square().sum(-1).numpy()

    def run():
        return cem_search(
            score,
            generator=np.random.default_rng(91),
            initial_mean=np.zeros((25, 2), dtype=np.float64),
            initial_std=np.ones((25, 2), dtype=np.float64),
            population=4,
            iterations=2,
            elite_count=2,
        )

    first = run()
    calls.clear()
    second = run()

    assert first.mean.shape == (25, 2)
    assert first.std.shape == (25, 2)
    assert len(first.iteration_best_scores) == 2
    assert len(calls) == 2
    assert np.isfinite(first.mean).all() and np.isfinite(first.std).all()
    assert np.isfinite(first.iteration_best_scores).all()
    np.testing.assert_array_equal(first.mean, second.mean)
    np.testing.assert_array_equal(first.std, second.std)
    np.testing.assert_array_equal(
        first.iteration_best_scores, second.iteration_best_scores
    )
