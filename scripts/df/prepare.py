"""Preflight all six selected artifacts and fit the shared train-only action scale."""

import argparse
import logging
from pathlib import Path
from scripts.df.artifacts import prepare_assets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--encoder-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG)
    path = prepare_assets(
        args.hdf5, args.manifest, args.encoder_root, args.output.resolve()
    )
    print("DF_ASSETS_READY", path, flush=True)


if __name__ == "__main__":
    main()
