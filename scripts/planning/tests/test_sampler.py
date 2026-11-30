"""Essential guided pyramid controls; no frozen trained model execution."""

from pathlib import Path
import importlib
import unittest
import torch


class SamplerTests(unittest.TestCase):
    def test_pyramid_guidance_preserves_context_and_rng_and_has_finite_effect(self):
        self.assertTrue(
            Path("scripts/planning/sampler.py").exists(), "Guided sampler missing"
        )
        sampler = importlib.import_module("scripts.planning.sampler")
        from scripts.df.diffusion import DiffusionSchedule

        torch.set_num_threads(1)
        matrix = sampler.pyramid_levels()
        self.assertEqual(tuple(matrix.shape), (55, 5))
        self.assertTrue(
            torch.equal((matrix[:-1] > matrix[1:]).sum(0), torch.full((5,), 50))
        )
        context = torch.zeros(1, 138)
        context[0, 10:] = 3
        goal = torch.ones(128)

        class AnalyticModel(torch.nn.Module):
            def forward(self, tokens, levels):
                self_context = tokens[:, 0, 10:]
                expected = torch.full_like(self_context, 3) * schedule.sqrt_alpha[9]
                torch.testing.assert_close(self_context, expected)
                return tokens * 0.0001

        schedule = DiffusionSchedule()
        model = AnalyticModel()
        global_state = torch.get_rng_state().clone()
        guided = sampler.sample_plan(
            model,
            schedule,
            context,
            goal,
            generator=torch.Generator().manual_seed(7),
            candidates=2,
        )
        plain = sampler.sample_plan(
            model,
            schedule,
            context,
            goal,
            generator=torch.Generator().manual_seed(7),
            candidates=2,
            guided=False,
        )
        again = sampler.sample_plan(
            model,
            schedule,
            context,
            goal,
            generator=torch.Generator().manual_seed(7),
            candidates=2,
        )
        self.assertTrue(torch.isfinite(guided.tokens).all())
        self.assertGreater(guided.max_gradient_norm, 0)
        self.assertGreater((guided.tokens - plain.tokens).abs().max().item(), 0)
        torch.testing.assert_close(guided.tokens, again.tokens, rtol=0, atol=0)
        torch.testing.assert_close(torch.get_rng_state(), global_state, rtol=0, atol=0)
        self.assertEqual(tuple(guided.tokens.shape), (2, 5, 138))
        # The guided step must reconstruct x0 from its adjusted noise, not keep raw x0.
        x = torch.ones(1, 2, 138)
        x[:, 0, 10:] = 3
        current = torch.tensor([[-1, 999]])
        following = torch.tensor([[-1, 979]])
        adjusted, norm = sampler.guided_step(
            model, schedule, x, current, following, goal, guided=True
        )
        torch.testing.assert_close(adjusted[:, 0], x[:, 0], rtol=0, atol=0)
        self.assertGreater(norm, 0)
        labels = torch.where(current < 0, 9, current)
        stabilized = torch.where(
            (current < 0)[..., None], schedule.sqrt_alpha[labels][..., None] * x, x
        )
        raw_x0 = stabilized * 0.0001
        noise = (
            schedule.sqrt_recip[labels][..., None] * stabilized - raw_x0
        ) / schedule.sqrt_recipm1[labels][..., None]
        negative_return_gradient = torch.zeros_like(x)
        negative_return_gradient[:, -1, 10:] = (raw_x0[:, -1, 10:] - goal) * 0.0001
        alpha_next = torch.where(
            following < 0,
            torch.ones_like(following, dtype=x.dtype),
            schedule.alpha_bar[following.clamp(min=0)],
        )[..., None]
        adjusted_noise = noise + (1 - alpha_next).sqrt() * negative_return_gradient
        new_x0 = (
            schedule.sqrt_recip[labels][..., None] * stabilized
            - schedule.sqrt_recipm1[labels][..., None] * adjusted_noise
        )
        expected = alpha_next.sqrt() * new_x0 + (1 - alpha_next).sqrt() * adjusted_noise
        expected = torch.where((current == following)[..., None], x, expected)
        torch.testing.assert_close(adjusted, expected)
