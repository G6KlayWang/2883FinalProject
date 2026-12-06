"""Download the small upstream PushT simulator namespace to a user-chosen directory."""

import argparse
from pathlib import Path
from urllib.request import urlretrieve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--ref",
        default="main",
        help="Source tag or ref chosen explicitly for the simulator",
    )
    args = parser.parse_args()
    files = [
        "stable_worldmodel/spaces.py",
        "stable_worldmodel/utils.py",
        "stable_worldmodel/envs/utils.py",
        "stable_worldmodel/envs/pusht/env.py",
    ]
    for filename in files:
        target = args.output / filename
        if target.exists():
            raise FileExistsError(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(
            f"https://raw.githubusercontent.com/galilai-group/stable-worldmodel/{args.ref}/{filename}",
            target,
        )
    print("Simulator source downloaded; use this directory as --simulator-source")


if __name__ == "__main__":
    main()
