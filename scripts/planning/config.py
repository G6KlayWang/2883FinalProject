from dataclasses import dataclass, asdict
import json
from pathlib import Path


@dataclass
class PlanningConfig:
    planner_seed: int = 20261130
    horizon: int = 5
    blocks: int = 10
    candidates: int = 16
    context: int = 5
    guidance_scale: float = 1.0
    sampling_steps: int = 50
    stabilization_level: int = 10

    @classmethod
    def load(cls, path):
        raw = json.loads(Path(path).read_text())
        return cls(**raw)
