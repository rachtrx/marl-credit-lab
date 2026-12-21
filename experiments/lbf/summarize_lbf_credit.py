"""Summarise LBF stress-test CSVs without requiring pandas."""

import argparse
import csv
import glob
import os
from collections import defaultdict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    groups = defaultdict(list)
    for path in glob.glob(os.path.join(args.input_dir, "lbf_*.csv")):
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                groups[(row["mode"], row["seed"])].append(row)
    fields = ["mode", "seed", "episodes", "overall_success", "last_1000_success", "failed_episodes", "mean_failed_max_progress"]
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for (mode, seed), rows in sorted(groups.items()):
            failures = [r for r in rows if r["success"] == "0"]
            writer.writerow({
                "mode": mode,
                "seed": seed,
                "episodes": len(rows),
                "overall_success": sum(int(r["success"]) for r in rows) / max(1, len(rows)),
                "last_1000_success": sum(int(r["success"]) for r in rows[-1000:]) / max(1, len(rows[-1000:])),
                "failed_episodes": len(failures),
                "mean_failed_max_progress": sum(float(r["max_progress"]) for r in failures) / max(1, len(failures)),
            })


if __name__ == "__main__":
    main()
