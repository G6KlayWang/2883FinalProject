"""One training-only two-dimensional action scale, shared across all six runs."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import json
import math
import numpy as np
from scripts.data.file_io import write_json_new
from scripts.data.loader import PreparedData, FRAMESKIP
from scripts.encoders.artifacts import identity_digest


@dataclass(frozen=True)
class ActionNormalizer:
    mean: np.ndarray
    std: np.ndarray
    count: int
    identity: dict

    def apply(self, actions: np.ndarray) -> np.ndarray:
        values = np.asarray(actions)
        if values.shape[-1] != 2 or not np.isfinite(values).all():
            raise ValueError("Actions must be finite with last dimension2")
        return np.ascontiguousarray(
            (values.astype(np.float64) - self.mean) / self.std, dtype=np.float32
        )

    def inverse(self, actions: np.ndarray) -> np.ndarray:
        values = np.asarray(actions)
        if values.shape[-1] != 2 or not np.isfinite(values).all():
            raise ValueError("Normalized actions must be finite with last dimension2")
        return np.ascontiguousarray(
            values.astype(np.float64) * self.std + self.mean, dtype=np.float32
        )

    def record(self) -> dict:
        return {
            "version": 1,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "count": self.count,
            "identity": self.identity,
        }

    @property
    def digest(self) -> str:
        return identity_digest(self.record())

    def save(self, path: Path) -> None:
        write_json_new(path, self.record())

    @classmethod
    def load(cls, path: Path, expected_identity: dict) -> "ActionNormalizer":
        value = json.loads(path.read_text())
        if value.get("version") != 1 or value.get("identity") != expected_identity:
            raise ValueError("Action normalizer source/split identity mismatch")
        mean, std = np.array(value["mean"], dtype=np.float64), np.array(
            value["std"], dtype=np.float64
        )
        if (
            mean.shape != (2,)
            or std.shape != (2,)
            or not np.isfinite(mean).all()
            or not np.isfinite(std).all()
            or (std <= 0).any()
            or value["count"] < 1
        ):
            raise ValueError("Invalid action normalizer statistics")
        return cls(mean, std, value["count"], value["identity"])


def fit_normalizer(prepared: PreparedData, *, std_floor: float) -> ActionNormalizer:
    if not math.isfinite(std_floor) or std_floor <= 0:
        raise ValueError("Action standard-deviation floor must be positive")
    count, mean, m2 = 0, np.zeros(2, dtype=np.float64), np.zeros(2, dtype=np.float64)
    rows = hashlib.sha256()
    episode_ids = prepared.manifest["splits"]["train"]
    with prepared._open() as handle:
        for episode_id in episode_ids:
            ep = prepared.manifest["episodes"][episode_id]
            used = (ep["length"] - 1) // FRAMESKIP * FRAMESKIP
            if used == 0:
                continue
            values = np.asarray(
                handle["action"][ep["offset"] : ep["offset"] + used], dtype=np.float64
            )
            if values.shape != (used, 2) or not np.isfinite(values).all():
                raise ValueError("Training actions must be finite2D rows")
            batch_mean = values.mean(0)
            delta = batch_mean - mean
            m2 += ((values - batch_mean) ** 2).sum(0) + delta**2 * count * used / (
                count + used
            )
            mean += delta * used / (count + used)
            count += used
            rows.update(
                np.column_stack((np.full(used, episode_id), np.arange(used)))
                .astype("<i8")
                .tobytes()
            )
    if count < 1:
        raise ValueError("No complete training action blocks")
    identity = {
        "source": prepared.manifest["source"],
        "manifest_digest": identity_digest(prepared.manifest),
        "fit_split": "train",
        "episode_ids": episode_ids,
        "row_digest": rows.hexdigest(),
        "scope": "unique-outgoing-actions-in-complete-phase0-blocks",
        "dimensions": 2,
        "broadcast_positions": 5,
        "variance": "population-float64",
        "std_floor": std_floor,
    }
    return ActionNormalizer(
        mean, np.maximum(np.sqrt(m2 / count), std_floor), count, identity
    )
