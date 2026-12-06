"""One train-only shared 2-D action scale, broadcast over the five actions."""

from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from scripts.data.file_io import write_json_new


@dataclass
class ActionNormalizer:
    mean: np.ndarray
    std: np.ndarray
    count: int

    def apply(self, actions):
        values = np.asarray(actions)
        if values.shape[-1] != 2 or not np.isfinite(values).all():
            raise ValueError("Actions must be finite with last dimension2")
        return np.ascontiguousarray(
            (values.astype(np.float64) - self.mean) / self.std, dtype=np.float32
        )

    def inverse(self, actions):
        values = np.asarray(actions)
        if values.shape[-1] != 2 or not np.isfinite(values).all():
            raise ValueError("Actions must be finite with last dimension2")
        return np.ascontiguousarray(
            values.astype(np.float64) * self.std + self.mean, dtype=np.float32
        )

    def save(self, path):
        write_json_new(
            path,
            {
                "mean": self.mean.tolist(),
                "std": self.std.tolist(),
                "count": self.count,
                "fit_split": "train",
                "scope": "unique-complete-phase0-actions",
            },
        )

    @classmethod
    def load(cls, path):
        value = json.loads(Path(path).read_text())
        fit_split = value.get("fit_split", value.get("identity", {}).get("fit_split"))
        mean, std = np.array(value["mean"], dtype=np.float64), np.array(
            value["std"], dtype=np.float64
        )
        if (
            fit_split != "train"
            or mean.shape != (2,)
            or std.shape != (2,)
            or not np.isfinite([mean, std]).all()
            or (std <= 0).any()
        ):
            raise ValueError(
                "Action normalizer must be finite2D fitted on training only"
            )
        return cls(mean, std, int(value["count"]))


def fit_normalizer(prepared, *, std_floor):
    count, mean, m2 = 0, np.zeros(2, dtype=np.float64), np.zeros(2, dtype=np.float64)
    with prepared._open() as handle:
        for episode_id in prepared.splits["train"]:
            ep = prepared.episodes[episode_id]
            used = (ep["length"] - 1) // 5 * 5
            if not used:
                continue
            values = np.asarray(
                handle["action"][ep["offset"] : ep["offset"] + used], dtype=np.float64
            )
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite training action")
            batch_mean = values.mean(0)
            delta = batch_mean - mean
            m2 += ((values - batch_mean) ** 2).sum(0) + delta**2 * count * used / (
                count + used
            )
            mean += delta * used / (count + used)
            count += used
    if count < 1:
        raise ValueError("No complete training blocks")
    return ActionNormalizer(mean, np.maximum(np.sqrt(m2 / count), std_floor), count)
