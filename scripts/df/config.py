"""Shared causal diffusion recipe, expressed as ordinary editable parameters."""

from dataclasses import dataclass, asdict
import json
from pathlib import Path


@dataclass
class DFConfig:
    window: int = 10
    width: int = 256
    layers: int = 4
    heads: int = 8
    feedforward: int = 1024
    timesteps: int = 1000
    sampling_steps: int = 50
    stabilization_level: int = 10
    batch_size: int = 1024
    max_updates: int = 50000
    warmup_updates: int = 2500
    learning_rate: float = 5e-4
    weight_decay: float = 1e-4
    seed: int = 0
    checkpoint_every: int = 5000
    validation_seed: int = 20261129

    def validate(self):
        if (
            self.window != 10
            or self.width % self.heads
            or min(
                self.batch_size,
                self.max_updates,
                self.warmup_updates,
                self.checkpoint_every,
            )
            < 1
        ):
            raise ValueError("Invalid model dimensions or update budget")

    def to_dict(self):
        return asdict(self)


def load_config(path):
    raw = json.loads(Path(path).read_text())
    cfg = DFConfig(**raw)
    cfg.validate()
    return cfg
