"""Essential check3: tokenwise corruption/loss, causal attention and known actions."""

import unittest
import torch
from scripts.df.tests.helpers import implementation


class DiffusionTests(unittest.TestCase):
    def test_analytic_noise_separate_weighted_losses_causality_and_ddim_actions(self):
        diffusion = implementation("diffusion")
        model_module = implementation("model")
        torch.set_num_threads(2)
        schedule = diffusion.DiffusionSchedule(timesteps=8, sampling_steps=4)
        time = torch.linspace(0, 8, 9, dtype=torch.float64) / 8
        abar = torch.cos((time + 0.008) / 1.008 * torch.pi * 0.5).square()
        abar = abar / abar[0]
        abar = (1 - (1 - abar[1:] / abar[:-1]).clamp(0, 0.999)).cumprod(0)
        torch.testing.assert_close(
            schedule.loss_weight,
            (abar / (1 - abar)).clamp(max=5).float(),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            schedule.sqrt_recipm1, (1 / abar - 1).sqrt().float(), rtol=0, atol=0
        )
        clean = torch.zeros(2, 4, 138)
        levels = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]])
        noise = torch.ones_like(clean)
        noised = schedule.corrupt(clean, levels, noise)
        torch.testing.assert_close(
            noised[..., 0], (1 - schedule.alpha_bar[levels]).sqrt()
        )
        prediction = torch.cat(
            (torch.ones(2, 4, 10) * 2, torch.ones(2, 4, 128) * 3), dim=-1
        )
        terms = schedule.loss(prediction, clean, levels)
        weight = schedule.loss_weight[levels].mean()
        torch.testing.assert_close(terms["action"], weight * 4)
        torch.testing.assert_close(terms["feature"], weight * 9)
        torch.testing.assert_close(terms["total"], weight * 13)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            model = model_module.CausalTransformer(
                width=16, layers=1, heads=2, feedforward=32
            )
        tokens = torch.randn(2, 4, 138)
        before = model(tokens, levels)
        changed = tokens.clone()
        changed[:, 2:] += 100
        after = model(changed, levels)
        torch.testing.assert_close(before[:, :2], after[:, :2], rtol=0, atol=0)
        truth = torch.randn(1, 10, 138)
        truth[:, 0, :10] = 0
        global_before = torch.get_rng_state().clone()
        result = diffusion.sample_action_conditioned(
            model,
            schedule,
            truth,
            generator=torch.Generator().manual_seed(77),
            stabilization_level=2,
        )
        torch.testing.assert_close(result[:, :2], truth[:, :2], rtol=0, atol=0)
        torch.testing.assert_close(result[:, :, :10], truth[:, :, :10], rtol=0, atol=0)
        self.assertTrue(torch.isfinite(result).all())
        torch.testing.assert_close(torch.get_rng_state(), global_before, rtol=0, atol=0)
