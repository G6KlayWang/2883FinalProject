"""Small HDF/feature fixtures; no encoder or simulator execution."""

from pathlib import Path
import hashlib
import importlib
import json
import h5py
import numpy as np
from scripts.data.tests.fixtures import make_dataset, DOWNLOAD
from scripts.data.schema import inspect_file
from scripts.data.splits import build_manifest
from scripts.data.loader import PreparedData
from scripts.data.file_io import sha256_file
from scripts.encoders.artifacts import identity_digest
from scripts.encoders.frames import population_ids
from scripts.encoders.feature_cache import FeatureCache


def implementation(name):
    if not (Path("scripts/df") / (name + ".py")).exists():
        raise AssertionError(name + " not implemented")
    return importlib.import_module("scripts.df." + name)


def fixture(root):
    path = make_dataset(root / "source.h5", (16,) * 20)
    manifest = build_manifest(inspect_file(path), DOWNLOAD, "synthetic")
    return PreparedData(path, manifest)


def features(root, prepared, split):
    ids, _ = population_ids(prepared.manifest, split, "phase0")
    directory = root / split
    directory.mkdir()
    values = np.repeat(
        (ids[:, :1] * 10000 + ids[:, 1:2]).astype(np.float32), 128, axis=1
    )
    np.save(directory / "features.npy", values)
    np.save(directory / "ids.npy", ids)
    identity = {
        "checkpoint_sha256": "1" * 64,
        "checkpoint_role": "final",
        "arm": "A",
        "config_hash": "2" * 64,
        "effective_transform_sha256": None,
        "row_digest": hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
        "frame_identity": {
            "source": prepared.manifest["source"],
            "manifest_digest": identity_digest(prepared.manifest),
            "split": split,
            "frame_policy": "phase0",
            "diagnostic_subset": False,
        },
    }
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "version": 1,
                "count": len(ids),
                "identity": identity,
                "files": {
                    name: sha256_file(directory / name)
                    for name in ("features.npy", "ids.npy")
                },
            }
        )
    )
    return FeatureCache(directory)
