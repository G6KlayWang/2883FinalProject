"""Episode-contained cached feature transitions; no image or simulator-label reads."""

from bisect import bisect_right
from itertools import accumulate
import numpy as np
from scripts.data.loader import PreparedData, window_count, FRAMESKIP
from scripts.encoders.feature_cache import FeatureCache
from scripts.encoders.transforms import ZcaTransform
from scripts.df.normalization import ActionNormalizer


class SequenceDataset:
    """K action/next-feature tokens plus e0; model batch prepends [0,e0]."""

    def __init__(
        self,
        prepared: PreparedData,
        cache: FeatureCache,
        normalizer: ActionNormalizer,
        *,
        horizon: int,
        stride: int = 1,
        transform: ZcaTransform | None = None,
    ):
        window_count(1, horizon, stride)
        split = cache.split
        if split not in ("train", "validation"):
            raise ValueError("Test rows remain closed")
        if not np.array_equal(cache.ids, prepared.population(split)):
            raise ValueError(
                "Feature rows differ from complete declared phase0 population"
            )
        if cache.config.get("effective_transform", False):
            raise ValueError(
                "Sequence training requires raw caches; apply the saved C transform here exactly once"
            )
        self.prepared, self.cache, self.normalizer = prepared, cache, normalizer
        self.horizon, self.stride, self.split = horizon, stride, split
        self.transform = transform
        self.features = (
            transform.apply(cache.features) if transform is not None else cache.features
        )
        self.episodes = prepared._episodes(split)
        counts = [window_count(ep["length"], horizon, stride) for ep in self.episodes]
        self.cumulative = list(accumulate(counts, initial=0))
        self.row_offsets = list(
            accumulate(
                ((ep["length"] - 1) // FRAMESKIP + 1 for ep in self.episodes), initial=0
            )
        )
        action_rows = []
        with prepared._open() as handle:
            for ep in self.episodes:
                used = (ep["length"] - 1) // FRAMESKIP * FRAMESKIP
                raw = np.asarray(
                    handle["action"][ep["offset"] : ep["offset"] + used],
                    dtype=np.float32,
                )
                action_rows.append(normalizer.apply(raw).reshape(-1, 10))
        self.action_offsets = list(
            accumulate((len(rows) for rows in action_rows), initial=0)
        )
        self.actions = (
            np.concatenate(action_rows)
            if action_rows
            else np.empty((0, 10), dtype=np.float32)
        )
        self.actions.setflags(write=False)
        self.identity = {
            "split": split,
            "horizon": horizon,
            "stride": stride,
            "windows": len(self),
            "feature_dim": 128,
            "arm": cache.config.get("arm"),
            "effective_transform": transform is not None
            or cache.config.get("effective_transform", False),
        }

    def __len__(self) -> int:
        return self.cumulative[-1]

    def __getitem__(self, index: int) -> dict:
        if type(index) is not int:
            raise TypeError("Window index must be an integer")
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        position = bisect_right(self.cumulative, index) - 1
        episode = self.episodes[position]
        macro_start = (index - self.cumulative[position]) * self.stride
        row = self.row_offsets[position] + macro_start
        values = np.array(
            self.features[row : row + self.horizon + 1], dtype=np.float32, copy=True
        )
        start = macro_start * FRAMESKIP
        action_row = self.action_offsets[position] + macro_start
        actions = self.actions[action_row : action_row + self.horizon]
        return {
            "tokens": np.concatenate((actions, values[1:]), axis=-1),
            "e0": values[0],
            "metadata": {
                "episode_id": episode["episode_id"],
                "split": self.split,
                "frame_indices": tuple(
                    start + j * FRAMESKIP for j in range(self.horizon + 1)
                ),
            },
        }


def model_tokens(sample: dict) -> np.ndarray:
    initial = np.concatenate((np.zeros(10, dtype=np.float32), sample["e0"]))
    return np.concatenate((initial[None], sample["tokens"]), axis=0)
