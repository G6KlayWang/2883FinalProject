"""Prepare a whole-family split and one train-only action normalizer."""

import argparse
from pathlib import Path
import h5py
import hdf5plugin  # registers the released image codec
import numpy as np
from scripts.data.file_io import read_json, write_json_new


def family_records(handle):
    lengths = np.asarray(handle["ep_len"], dtype=int)
    offsets = np.asarray(handle["ep_offset"], dtype=int)
    if (
        not len(lengths)
        or (lengths <= 0).any()
        or not np.array_equal(offsets, np.r_[0, np.cumsum(lengths)[:-1]])
    ):
        raise ValueError("Episodes must have positive lengths and contiguous offsets")
    total = int(lengths.sum())
    for key, width in [("action", 2), ("state", 7)]:
        if handle[key].shape != (total, width):
            raise ValueError("Invalid dataset shape: " + key)
    if handle["pixels"].shape != (total, 224, 224, 3):
        raise ValueError("Expected released RGB images (N,224,224,3)")
    groups, families = {}, []
    episodes = []
    for eid, (offset, length) in enumerate(zip(offsets, lengths)):
        initial = tuple(np.asarray(handle["state"][offset], dtype=np.float32).tolist())
        if not np.isfinite(initial).all():
            raise ValueError("Nonfinite initial simulator state")
        if initial not in groups:
            groups[initial] = len(families)
            families.append([])
        family = groups[initial]
        families[family].append(eid)
        episodes.append(
            {
                "episode_id": eid,
                "offset": int(offset),
                "length": int(length),
                "family_id": family,
            }
        )
    return episodes, families


def prepare(path, output, seed=42):
    with h5py.File(path, "r") as handle:
        episodes, families = family_records(handle)
    fixed = read_json(Path(__file__).with_name("family_split.json"))
    if len(families) == 185 and seed == 42:
        assignment = {key: fixed[key] for key in ("train", "validation", "test")}
        mode = "reported-family-membership"
    else:
        order = np.random.default_rng(seed).permutation(len(families)).tolist()
        held = len(families) // 20
        assignment = {
            "train": sorted(order[: len(order) - 2 * held]),
            "validation": sorted(order[len(order) - 2 * held : len(order) - held]),
            "test": sorted(order[len(order) - held :]),
        }
        mode = "numpy-family-permutation-for-other-datasets"
    splits = {
        key: sorted(e for f in ids for e in families[f])
        for key, ids in assignment.items()
    }
    record = {
        "seed": seed,
        "split_unit": "family",
        "split_rule": mode,
        "episodes": episodes,
        "family_splits": assignment,
        "splits": splits,
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json_new(output / "splits.json", record)
    from scripts.data.loader import PreparedData
    from scripts.df.normalization import fit_normalizer

    normalizer = fit_normalizer(PreparedData(path, record), std_floor=1e-8)
    normalizer.save(output / "action-normalizer.json")
    print({name: len(ids) for name, ids in splits.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.hdf5, args.output, args.seed)


if __name__ == "__main__":
    main()
