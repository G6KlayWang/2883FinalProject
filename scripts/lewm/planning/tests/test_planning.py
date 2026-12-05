import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch

from scripts.lewm.planning.planner import run_task
from scripts.lewm.planning.provenance import select_tasks
from scripts.lewm.planning.merge import validate_coverage
from scripts.lewm.planning.cem import optimize, population_noise, warm_start


class PlanningTests(unittest.TestCase):
    def test_cem_objective_and_fixed_population_rng(self):
        previous = torch.arange(50, dtype=torch.float32).reshape(5, 10)
        mean = warm_start(previous, device='cpu')
        self.assertTrue(torch.equal(mean[:4], previous[1:]))
        self.assertTrue(torch.equal(mean[4], torch.zeros(10)))
        noise = population_noise(42)
        self.assertEqual(noise.shape, (30, 300, 5, 10))
        self.assertTrue(torch.equal(noise, population_noise(42)))
        def cost(actions):
            return (actions[:, 0, 0] - .25).square()
        first, diagnostics = optimize(cost, noise, warm_start(None, device='cpu'))
        second, _ = optimize(cost, population_noise(42), warm_start(None, device='cpu'))
        self.assertTrue(torch.equal(first, second))
        self.assertLess(diagnostics['final_mean_cost'], 1e-4)
        self.assertEqual(diagnostics['initial_mean_cost'], .25 ** 2)

    def test_closed_loop_uses_executed_actions_and_slides_real_history(self):
        class Normalizer:
            def apply(self, x):
                return np.asarray(x, dtype=np.float32)
            def inverse(self, x):
                return np.asarray(x)
        class Environment:
            value = 0
            def step(self, action):
                self.value += 1
            def render(self):
                return np.full((1, 1, 3), self.value, dtype=np.uint8)
            def _get_obs(self):
                return np.asarray([self.value, 0, 0, 0, 0, 0, 0], dtype=float)
        histories = []
        seeds = []
        def solver(features, observed, target, previous, generator):
            histories.append((features.clone(), observed.clone()))
            seeds.append(generator.initial_seed())
            return torch.full((5, 10), 2.0), {"cost": 1.0}
        def encode(encoder, images, device):
            return torch.tensor([[float(image[0, 0, 0])] * 128 for image in images])
        task = {"task_id": "matched-001", "task_index": 1, "episode_id": 10,
                "family_id": 2, "offset": 0, "start_state": [0.] * 7,
                "goal_state": [99., 0, 0, 0, 0, 0, 0],
                "_bounds": {"min": [-1., -1.], "max": [1., 1.]}}
        env = Environment()
        with patch('scripts.lewm.planning.planner.reset_prefix', return_value=([env.render()], [])), patch('scripts.lewm.planning.planner.encode_images', side_effect=encode):
            result = run_task(env, None, SimpleNamespace(normalizer=Normalizer()), task,
                              np.zeros(7), np.zeros((25, 2)), env.render(), solver,
                              device='cpu', blocks=10)
        self.assertEqual(result['final']['block'], 10)
        self.assertEqual(result['action_components'], 100)
        self.assertEqual(histories[0][0].shape, (1, 128))
        self.assertEqual(histories[0][1].shape, (0, 10))
        self.assertEqual(histories[3][0][:, 0].tolist(), [5., 10., 15.])
        self.assertTrue(torch.equal(histories[3][1], torch.ones((2, 10))))
        self.assertEqual(len(set(seeds)), 10)
        self.assertEqual(result['clipped_components'], 100)

    def test_shards_and_merger_require_exact_population(self):
        tasks = [{"task_id": f"matched-{i:03d}", "task_index": i} for i in range(54)]
        shards = [select_tasks(tasks, None, i, 3) for i in range(3)]
        self.assertEqual({t['task_index'] for shard in shards for t in shard}, set(range(54)))
        validate_coverage(tasks)
        with self.assertRaises(ValueError):
            validate_coverage(tasks[:-1])
        with self.assertRaises(ValueError):
            validate_coverage(tasks + [tasks[0]])
        with self.assertRaises(ValueError):
            select_tasks(tasks, ['matched-001', 'matched-001'], None, None)


if __name__ == '__main__':
    unittest.main()
