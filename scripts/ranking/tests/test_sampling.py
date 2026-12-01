import torch

from scripts.df.diffusion import DiffusionSchedule, sample_action_conditioned
from scripts.ranking.sampling import sample_known_actions


class TinyDenoiser(torch.nn.Module):
    def forward(self, tokens, levels):
        level = levels[..., None].to(tokens.dtype) / 1000
        return tokens * 0.125 + level * 0.01


def test_two_context_adapter_matches_first_five_reference_tokens():
    model = TinyDenoiser().eval()
    schedule = DiffusionSchedule()
    truth = torch.linspace(-0.5, 0.5, 10 * 138).reshape(1, 10, 138)
    truth[:, 0, :10] = 0
    seed = 143

    reference = sample_action_conditioned(
        model,
        schedule,
        truth,
        generator=torch.Generator().manual_seed(seed),
    )
    actual = sample_known_actions(
        model,
        schedule,
        truth[0, :2],
        truth[:, 2:7, :10],
        generator=torch.Generator().manual_seed(seed),
    )

    torch.testing.assert_close(actual, reference[:, 2:7], rtol=0, atol=0)

    paired = sample_known_actions(
        model,
        schedule,
        truth[0, :2],
        truth[:, 2:7, :10].expand(3, -1, -1).contiguous(),
        generator=torch.Generator().manual_seed(seed),
    )
    torch.testing.assert_close(paired[0], paired[1], rtol=0, atol=0)
    torch.testing.assert_close(paired[0], paired[2], rtol=0, atol=0)
