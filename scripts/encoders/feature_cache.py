"""Raw cached features paired with explicit episode/frame IDs and split labels."""

from pathlib import Path
import json
import numpy as np


class FeatureCache:
    def __init__(self, path, split):
        self.path, self.split = Path(path), split
        if split not in ("train", "validation"):
            raise ValueError("Feature development uses train/validation only")
        self.features = np.load(
            self.path / "features.npy", mmap_mode="r", allow_pickle=False
        )
        self.ids = np.load(self.path / "ids.npy", mmap_mode="r", allow_pickle=False)
        self.config = (
            json.loads((self.path / "config.json").read_text())
            if (self.path / "config.json").is_file()
            else {"split": split, "arm": "unspecified"}
        )
        if (
            self.config.get("split") != split
            or self.features.ndim != 2
            or self.features.shape[1] != 128
            or self.features.dtype != np.float32
            or self.ids.shape != (len(self.features), 2)
            or not np.isfinite(self.features).all()
        ):
            raise ValueError(
                "Cache must contain aligned finite float32(N,128) features and(N,2) IDs"
            )
