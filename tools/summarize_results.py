"""Print the completed benchmark tables using only the Python standard library."""

import argparse
import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARMS = ("A", "B", "C", "D", "E", "G")
TARGETS = ("Gaussian", "Laplace", "VICReg", "Elliptical Laplace", "Exponent 0.5", "Uniform")


def read_rows(directory, name):
    with (directory / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    return "\n".join(lines + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def summarize(directory):
    planning = read_rows(directory, "planning.csv")
    lookup = {(row["arm"], row["model"]): row for row in planning}
    if len(lookup) != 12 or len(planning) != 12:
        raise ValueError("Expected exactly six arms and two planners.")
    output = []
    for arm, target in zip(ARMS, TARGETS):
        df, lewm = lookup[arm, "DF"], lookup[arm, "LEWM"]
        if int(df["tasks"]) != 54 or int(lewm["tasks"]) != 54:
            raise ValueError("Each arm must contain 54 tasks.")
        output.append([
            f"{arm} ({target})", df["success_any_count"], lewm["success_any_count"],
            df["success_final_count"], lewm["success_final_count"],
            f"{float(df['final_distance_median_px']):.2f}",
            f"{float(lewm['final_distance_median_px']):.2f}",
        ])
    text = "# Completed closed-loop planning\n\n"
    text += table(["Arm", "DF any /54", "LeWM any /54", "DF final /54", "LeWM final /54", "DF distance (px)", "LeWM distance (px)"], output)
    text += "\n\nDF uses guided diffusion; LeWM uses CEM. Both execute 50 actions with ten replans. "
    text += "D failed its encoder moment gate. Experiment arm G is report arm F.\n"
    ranking = read_rows(directory, "ranking.csv")
    rows = []
    for arm in ARMS:
        choices = {r["model"]: r for r in ranking if r["arm"] == arm and r["horizon_blocks"] == "1"}
        rows.append([arm] + [choices[model]["selection_success_count"] for model in ("true_features", "DF_8draw", "LEWM")])
    text += "\n# One-block fixed-candidate selection\n\n"
    text += table(["Arm", "True-feature reference /54", "DF eight-draw /54", "LeWM /54"], rows)
    text += "\n\nSelection chooses among 63 recorded distractors. It is distinct from closed-loop planning. "
    text += "See the CSV files for every horizon and docs/metrics.md for definitions.\n"
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, help="Write Markdown here; otherwise print it.")
    args = parser.parse_args()
    text = summarize(args.results)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
