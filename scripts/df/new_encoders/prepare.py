"""Validate the approved D/E/G encoders and create fresh DF-003 assets."""

import argparse
import logging
from pathlib import Path

from scripts.df.new_encoders.assets import prepare_assets
from scripts.df.runtime import verify_source


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--input-map", type=Path, required=True)
    result.add_argument("--shared-assets", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--code-revision", required=True)
    return result


def main() -> None:
    args = parser().parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    verify_source(args.code_revision)
    path = prepare_assets(
        args.input_map,
        args.shared_assets,
        args.output.resolve(),
        code_revision=args.code_revision,
    )
    print("DF003_ASSETS_READY", path, flush=True)


if __name__ == "__main__":
    main()
