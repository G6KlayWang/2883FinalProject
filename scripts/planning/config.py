"""One immutable evaluation recipe shared by six frozen models."""

from dataclasses import dataclass, asdict
import json
from pathlib import Path
from scripts.encoders.artifacts import identity_digest


@dataclass(frozen=True)
class PlanningConfig:
    version: int = 2
    selection_seed: int = 20261130
    pilot_seed: int = 20261201
    planner_seed: int = 20261130
    matched_per_family: int = 6
    pilot_per_family: int = 1
    horizon: int = 5
    context: int = 5
    candidates: int = 16
    blocks: int = 10
    guidance_scale: float = 1.0
    guidance_at_current_999: str = "plain-DDIM-no-guidance"
    sampling_steps: int = 50
    stabilization_level: int = 10
    matched_estimate_limit_seconds: int = 3600
    maximum_clip_fraction: float = 0.5
    training_revision: str = "cd3ced5140fd7a14b696bac8d6e17d46bc7d3e7b"

    def digest(self) -> str:
        return identity_digest(asdict(self))

    @classmethod
    def load(cls, path: Path) -> "PlanningConfig":
        raw = json.loads(path.read_text())
        expected = asdict(cls())
        if raw != expected:
            raise ValueError("Planning recipe differs from frozen shared settings")
        return cls()
