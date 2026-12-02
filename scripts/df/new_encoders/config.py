"""Strict DF-003 fresh 200k configuration over the shared DF recipe."""

from dataclasses import asdict
import json
from pathlib import Path

from scripts.df.config import DFConfig
from scripts.encoders.artifacts import identity_digest

TARGET_UPDATES = 200_000
CHECKPOINT_COUNT = 41  # initialization and every 5,000-update boundary
DEFAULT_CONFIG = Path(__file__).parent / "configs/deg200k.json"


class FreshDFConfig:
    """Delegate the fixed numerical recipe while changing only budget and retention."""

    def __init__(self, values: dict):
        defaults = asdict(DFConfig())
        expected = dict(defaults)
        expected.update(
            profile="df003-deg-200k",
            max_updates=TARGET_UPDATES,
            keep_checkpoints=CHECKPOINT_COUNT,
        )
        if values != expected:
            raise ValueError(
                "DF-003 config: only the update target and retention may differ"
            )
        base = DFConfig(**defaults)
        base.validate()
        self._base = base
        self._values = expected

    def validate(self) -> None:
        self._base.validate()
        if (
            self.max_updates != TARGET_UPDATES
            or self.keep_checkpoints != CHECKPOINT_COUNT
        ):
            raise ValueError("DF-003 update/retention controls changed")

    def to_dict(self) -> dict:
        return dict(self._values)

    def digest(self) -> str:
        return identity_digest(self.to_dict())

    def __getattr__(self, name: str):
        if name in self._values:
            return self._values[name]
        raise AttributeError(name)


def load_deg200k_config(path: Path = DEFAULT_CONFIG) -> FreshDFConfig:
    value = json.loads(Path(path).read_text())
    return FreshDFConfig(value)
