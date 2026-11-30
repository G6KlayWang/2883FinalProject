"""Episode-contained cached feature transitions; no image or simulator-label reads."""

from bisect import bisect_right
from itertools import accumulate
import numpy as np
from scripts.data.loader import PreparedData, window_count, FRAMESKIP
from scripts.encoders.artifacts import identity_digest
from scripts.encoders.feature_cache import FeatureCache
from scripts.encoders.frames import population_ids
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
        transform_sha256: str | None = None
    ):
        window_count(1, horizon, stride)
        split = cache.identity["frame_identity"]["split"]
        if split not in ("train", "validation"):
            raise ValueError("DF readiness keeps test rows closed")
        cache.require_candidate(split)
        frame = cache.identity["frame_identity"]
        if (
            frame["source"] != prepared.manifest["source"]
            or frame["manifest_digest"] != identity_digest(prepared.manifest)
            or frame["frame_policy"] != "phase0"
        ):
            raise ValueError("Feature source/manifest/phase0 population mismatch")
        expected, _ = population_ids(prepared.manifest, split, "phase0")
        if not np.array_equal(cache.ids, expected):
            raise ValueError(
                "Feature rows/IDs differ from complete declared population"
            )
        if cache.identity.get("effective_transform_sha256") is not None:
            raise ValueError(
                "Sequence adapter requires raw cache; refuses double transform"
            )
        if (transform is None) != (transform_sha256 is None):
            raise ValueError("Saved transform and exact manifest hash must be paired")
        if normalizer.identity["source"] != prepared.manifest[
            "source"
        ] or normalizer.identity["manifest_digest"] != identity_digest(
            prepared.manifest
        ):
            raise ValueError("Action normalizer source/manifest differs")
        self.prepared, self.cache, self.normalizer = prepared, cache, normalizer
        self.horizon, self.stride, self.split = horizon, stride, split
        self.transform, self.transform_sha256 = transform, transform_sha256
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
            "feature_manifest_sha256": cache.digest,
            "normalizer_digest": normalizer.digest,
            "transform_sha256": transform_sha256,
            "horizon": horizon,
            "stride": stride,
            "split": split,
            "windows": len(self),
            "sampling": "uniform-windows-drop-last",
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
