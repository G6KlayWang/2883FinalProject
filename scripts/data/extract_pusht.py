"""Stream-decompress a PushT zstandard archive without overwriting existing data."""

import argparse
from pathlib import Path
import shutil
import zstandard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.archive.open("rb") as source, args.output.open("xb") as target:
        with zstandard.ZstdDecompressor().stream_reader(source) as stream:
            shutil.copyfileobj(stream, target)


if __name__ == "__main__":
    main()
