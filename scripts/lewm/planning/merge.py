"""Merge task shards by semantic coverage without deployment receipts."""

import argparse
from pathlib import Path
from scripts.data.file_io import read_json, write_json_new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", nargs="+", type=Path, required=True)
    parser.add_argument("--expected-tasks", type=int, default=54)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    arms = {}
    for path in args.reports:
        report = read_json(path)
        arm = report["arm"]
        rows = arms.setdefault(arm, [])
        for task_id in report["task_ids"]:
            row = read_json(path.parent / (task_id + ".json"))
            if len(row["boundaries"]) != 10:
                raise ValueError("Incomplete task")
            rows.append(row)
    result = {}
    for arm, rows in arms.items():
        ids = [r["task_id"] for r in rows]
        if len(ids) != args.expected_tasks or len(set(ids)) != len(ids):
            raise ValueError("Missing or duplicate tasks")
        result[arm] = {
            "tasks": len(rows),
            "success_any_count": sum(r["success_any"] for r in rows),
            "success_final_count": sum(r["final"]["native_success"] for r in rows),
        }
    write_json_new(args.output, result)


if __name__ == "__main__":
    main()
