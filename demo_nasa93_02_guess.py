"""Estimate software effort and defects from historical NASA93 projects."""

import argparse
import csv
import math
from pathlib import Path
from statistics import median, quantiles


def read_projects(path):
    with path.open(encoding="utf-8", newline="") as source:
        for record in csv.DictReader(source):
            project = {}
            for name, raw_value in record.items():
                if name.endswith("X"):
                    continue
                value = raw_value.strip()
                if value in ("", "?"):
                    project[name] = None
                elif name[0].isupper():
                    project[name] = float(value)
                else:
                    project[name] = value
            yield project


def positive_size(value):
    size = float(value)
    if not math.isfinite(size) or size <= 0:
        raise argparse.ArgumentTypeError("code size must be a positive finite number")
    return size


def comparable_values(projects, outcome, size):
    known = [project for project in projects if project[outcome] is not None]
    if size is not None:
        sized = [project for project in known if project["Kloc+"] is not None]
        # Compare relative size differences because project sizes vary widely.
        known = sorted(
            sized, key=lambda project: abs(math.log1p(project["Kloc+"]) - math.log1p(size))
        )[:15]
    return [project[outcome] for project in known]


def print_estimate(values, question, unit, show_budget=False):
    print(f"\n{question}")
    if not values:
        print("  No comparable historical values are available.")
        return

    low, _, high = quantiles(values, method="inclusive") if len(values) > 1 else values * 3
    print(f"  Plan for about {math.ceil(median(values)):,} {unit}.")
    print(f"  The middle half of {len(values)} historical values spans "
          f"{math.floor(low):,} to {math.ceil(high):,} {unit}, rounded outward.")
    if show_budget:
        print(f"  For a budget with more headroom, use {math.ceil(high):,} {unit}. "
              "About three quarters of these projects used that much or less.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kloc", type=positive_size, help="estimated thousands of lines of code")
    args = parser.parse_args()

    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    projects = list(read_projects(path))
    if args.kloc is None:
        print("With no details about the proposed project, these are provisional estimates "
              "based on the full NASA93 dataset.")
    else:
        print(f"For an estimated {args.kloc:g} thousand lines of code, each estimate uses "
              "up to 15 historical projects closest in size with the relevant outcome.")
        sizes = [project["Kloc+"] for project in projects if project["Kloc+"] is not None]
        if sizes and not min(sizes) <= args.kloc <= max(sizes):
            print("The proposed size is outside the historical range, so the closest "
                  "projects may be poor comparisons.")

    print_estimate(comparable_values(projects, "Effort-", args.kloc),
                   "How many staff-months should I budget?", "staff-months", show_budget=True)
    print_estimate(comparable_values(projects, "Defects-", args.kloc),
                   "How many defects should QA expect?", "defects")
    print("  Tester headcount also depends on QA throughput and the time available for testing.")


if __name__ == "__main__":
    main()
