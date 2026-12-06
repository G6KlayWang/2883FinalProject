"""Select encoder weights by eligible validation pose score and fixed tie rule."""

import argparse
import math
from pathlib import Path
from scripts.data.file_io import read_json, write_json_new


def select_weight(records, arm, policy):
    candidates = [r for r in records if r["arm"] == arm]
    if not candidates:
        raise ValueError("No matching candidates")
    if any(
        r["seed"] != 0
        or r["score_split"] != "validation"
        or r["checkpoint_role"] != "final"
        for r in candidates
    ):
        raise ValueError("Use seed0 final validation scores only")
    eligible = [r for r in candidates if r["eligible"]]
    if not eligible:
        raise ValueError("No eligible candidate; thresholds are not relaxed")
    best = min(r["score"] for r in eligible)
    denominator = max(abs(best), policy["tie_denominator_floor"])
    ties = [
        r for r in eligible if r["score"] - best <= policy["tie_fraction"] * denominator
    ]
    anchor = 1.0 if arm == "C" else 10.0
    return min(ties, key=lambda r: (abs(math.log2(r["rho"] / anchor)), r["rho"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", nargs="+", type=Path, required=True)
    parser.add_argument("--arm", choices=("A", "B", "C"), required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/encoder.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json_new(
        args.output,
        select_weight(
            [read_json(p) for p in args.reports],
            args.arm,
            read_json(args.config)["probe"],
        ),
    )


if __name__ == "__main__":
    main()
