"""Literal experiment control seeds and an explicit arithmetic fallback.

The fixed tables preserve reported initialization, regularizer, data-order,
probe, candidate and planner streams. New per-image appearance keys use the
arithmetic rule below; newly trained encoders are not exact stochastic replays.
"""

import json
from pathlib import Path
import torch

SEEDS = json.loads(Path(__file__).with_name("seeds.json").read_text())
STREAM_IDS = {
    "initialization": 1,
    "directions": 2,
    "targets": 3,
    "loader": 4,
    "augmentation": 5,
    "data": 6,
    "probes": 7,
    "batchnorm-diagnostic": 8,
    "ranking-sampler": 9,
    "ranking-sampler-repeat": 10,
    "ranking-distractors": 11,
    "ranking-noise": 12,
    "planning": 13,
    "lewm-cem-population": 14,
}


def keyed_seed(seed, *parts):
    key = "/".join(map(str, (seed, *parts)))
    if key in SEEDS:
        return SEEDS[key]
    if not parts or parts[0] not in STREAM_IDS:
        raise ValueError("Unknown named random stream")
    values = list(parts[1:])
    if parts[0] == "probes" and values and isinstance(values[0], str):
        values[0] = {"initialization": 1, "order": 2}[values[0]]
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError("Logical random keys must be nonnegative integers")
    # Named stream plus logical coordinates, stated in ordinary integer arithmetic.
    multipliers = [1_000_003, 10_007, 101, 17]
    if len(values) > len(multipliers):
        raise ValueError("Too many seed coordinates")
    return (
        seed
        + 10_000_019 * STREAM_IDS[parts[0]]
        + sum((value + 1) * factor for value, factor in zip(values, multipliers))
    ) % (2**63 - 1)


class RandomStreams:
    def __init__(self, seed):
        self.generators = {
            name: torch.Generator().manual_seed(keyed_seed(seed, name))
            for name in ("directions", "targets")
        }

    def __getitem__(self, name):
        return self.generators[name]

    def state_dict(self):
        return {
            name: generator.get_state().clone()
            for name, generator in self.generators.items()
        }

    def load_state_dict(self, values):
        if set(values) != set(self.generators):
            raise ValueError("Both regularizer stream states are required")
        for name, state in values.items():
            self.generators[name].set_state(state.cpu())
