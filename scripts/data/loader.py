"""Portable PushT readers with family, episode, split and alignment validation."""

from contextlib import contextmanager
from pathlib import Path
from bisect import bisect_right
from itertools import accumulate
import h5py
import hdf5plugin
import numpy as np
from PIL import Image

FRAMESKIP = 5


def resize_rgb(image):
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("Expected uint8 HWC RGB image")
    resized = np.asarray(
        Image.fromarray(image).resize((96, 96), Image.Resampling.BILINEAR)
    )
    return np.ascontiguousarray(
        resized.transpose(2, 0, 1), dtype=np.float32
    ) / np.float32(255)


def window_count(length, horizon, stride=1):
    if any(type(v) is not int or v <= 0 for v in (length, horizon, stride)):
        raise ValueError("Length, horizon and stride must be positive integers")
    return max(0, ((length - 1) // FRAMESKIP - horizon) // stride + 1)


class PreparedData:
    def __init__(self, path, split_config):
        self.path = Path(path)
        self.split_config = split_config
        self.episodes = split_config["episodes"]
        self.splits = split_config["splits"]
        with self._open() as handle:
            from scripts.data.prepare import family_records

            actual, families = family_records(handle)
        if any(
            any(ep[key] != item[key] for key in ("episode_id", "offset", "length"))
            for ep, item in zip(self.episodes, actual)
        ) or len(actual) != len(self.episodes):
            raise ValueError("Split episode layout differs from HDF5")
        self.episodes = actual
        all_ids = [eid for ids in self.splits.values() for eid in ids]
        if set(self.splits) != {"train", "validation", "test"} or sorted(
            all_ids
        ) != list(range(len(actual))):
            raise ValueError("Splits must cover every episode exactly once")
        membership = {eid: split for split, ids in self.splits.items() for eid in ids}
        if any(len({membership[eid] for eid in group}) != 1 for group in families):
            raise ValueError("Shared-start trajectory family crosses splits")
        self._stamp = self.path.stat().st_size, self.path.stat().st_mtime_ns

    @contextmanager
    def _open(self):
        if (
            hasattr(self, "_stamp")
            and (self.path.stat().st_size, self.path.stat().st_mtime_ns) != self._stamp
        ):
            raise ValueError("Dataset changed during use")
        with h5py.File(self.path, "r") as handle:
            yield handle

    def _episodes(self, split):
        if split not in ("train", "validation"):
            raise ValueError("Development pipeline keeps test split closed")
        return [self.episodes[eid] for eid in self.splits[split]]

    def population(self, split):
        return np.asarray(
            [
                (ep["episode_id"], step)
                for ep in self._episodes(split)
                for step in range(0, ep["length"], FRAMESKIP)
            ],
            dtype=np.int64,
        )

    def states(self, ids):
        with self._open() as h:
            return np.stack(
                [
                    h["state"][self.episodes[int(eid)]["offset"] + int(step)]
                    for eid, step in ids
                ]
            )


class FrameDataset:
    def __init__(self, prepared, split):
        self.prepared, self.split = prepared, split
        self.ids = prepared.population(split)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        eid, step = self.ids[index]
        with self.prepared._open() as h:
            return resize_rgb(
                np.asarray(h["pixels"][self.prepared.episodes[eid]["offset"] + step])
            )


class MeasurementReader:
    def __init__(self, prepared, purpose="evaluation"):
        if purpose not in ("evaluation", "probe"):
            raise ValueError("Simulator labels are measurement-only")
        self.prepared = prepared

    def read(self, episode_id, frames):
        if (
            episode_id
            not in self.prepared.splits["train"] + self.prepared.splits["validation"]
        ):
            raise ValueError("Test labels remain closed")
        ids = np.asarray([[episode_id, step] for step in frames])
        if any(
            step < 0 or step >= self.prepared.episodes[episode_id]["length"]
            for step in frames
        ):
            raise ValueError("Frame index outside episode")
        return {"state": self.prepared.states(ids)}
