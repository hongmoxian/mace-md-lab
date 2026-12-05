"""Summarize paired LAMMPS timings as CSV on standard output."""
import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median
import sys


def main():
    with Path(__file__).with_name("windows.csv").open(newline="") as source:
        groups = defaultdict(dict)
        for row in csv.DictReader(source):
            group = groups[row["system"], row["gpu"]]
            number = int(row["window"])
            if number in group:
                raise ValueError(f"Duplicate window {number} for {row['system']}/{row['gpu']}")
            times = [float(row[r + "_ms_per_step"]) for r in "ABC"]
            if not all(isfinite(t) and t > 0 for t in times):
                raise ValueError(f"Invalid timing in {row}")
            if len({row[r + "_rebuilds"] for r in "ABC"}) != 1:
                raise ValueError(f"Neighbor rebuild counts differ in {row}")
            group[number] = times
    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(["system", "gpu", "A_ms", "B_ms", "C_ms", "A_over_B",
                     "B_over_C", "A_over_C", "C_faster_windows", "windows"])
    for (case, gpu), windows in groups.items():
        if set(windows) != set(range(1, 9)):
            raise ValueError(f"Expected windows 1 to 8 for {case}/{gpu}")
        a, b, c = map(median, zip(*windows.values()))
        wins = sum(row[2] < row[0] for row in windows.values())
        output.writerow([case, gpu, *(f"{v:.6f}" for v in (a, b, c, a/b, b/c, a/c)),
                         wins, len(windows)])


if __name__ == "__main__":
    main()
