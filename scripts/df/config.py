"""One root-adopted DF readiness recipe; production execution is a separate gate."""

from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
from scripts.encoders.artifacts import identity_digest

UPSTREAM_REVISION = "475e0bcab87545e48b24b39fb46a81fe59d80594"


@dataclass(frozen=True)
class DFConfig:
    profile: str = "readiness"
    upstream_revision: str = UPSTREAM_REVISION
    objective: str = "pred_x0"
    causal: bool = True
    noise_schedule: str = "cosine"
    cosine_offset: float = 0.008
    noise_clamp: float = 20.0
    loss_weighting: str = "min(SNR,5)-upstream-code-over-unused-yaml-flag"
    action_loss_weight: float = 1.0
    feature_loss_weight: float = 1.0
    ddim_eta: float = 0.0
    action_scaling: str = "shared-2d-unique-complete-phase0-train-broadcast5"
    feature_scaling: str = "raw-A-B-saved-train-ZCA-C"
    initial_token: str = "zero-normalized-action-and-e0"
    prediction_context: int = 2
    dropout: float = 0.0
    beta1: float = 0.9
    beta2: float = 0.999
    optimizer_epsilon: float = 1e-8
    precision: str = "float32-no-TF32-deterministic"
    noise_generator_device: str = "cpu"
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
    keep_checkpoints: int = 2
    validation_every: int = 1000
    validation_windows: int = 64
    validation_seed: int = 20261129
    max_seconds: float = 86400.0
    std_floor: float = 1e-8

    def validate(self) -> None:
        defaults = asdict(DFConfig())
        for key, value in asdict(self).items():
            expected = defaults[key]
            if type(expected) is bool and type(value) is not bool:
                raise ValueError(f"{key} must be a boolean")
            if type(expected) is int and type(value) is not int:
                raise ValueError(f"{key} must be an integer")
            if type(expected) is float and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{key} must be a finite number")
        if self.profile not in ("readiness", "synthetic"):
            raise ValueError("Unsupported DF profile")
        if self.profile == "readiness" and self != DFConfig():
            raise ValueError("Shared adopted DF recipe changed")
        if (
            self.window != 10
            or self.width < 8
            or self.width % 4
            or self.width % self.heads
            or self.batch_size < 1
            or self.max_updates < 1
            or self.warmup_updates < 1
            or self.checkpoint_every < 1
            or self.keep_checkpoints < 1
        ):
            raise ValueError("Invalid DF dimensions/budget")

    def to_dict(self) -> dict:
        return asdict(self)

    def digest(self) -> str:
        return identity_digest(self.to_dict())


def load_config(path: Path) -> DFConfig:
    value = json.loads(path.read_text())
    config = DFConfig(**value)
    config.validate()
    if config.profile != "readiness":
        raise ValueError("CLI does not execute synthetic test recipes")
    return config
