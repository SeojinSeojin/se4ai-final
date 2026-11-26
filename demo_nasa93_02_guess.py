"""Estimate software effort and defects using historical NASA93 projects."""

import argparse
import csv
import math
from pathlib import Path
from statistics import median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
NEIGHBOR_COUNT = 10


def numeric_value(row, column):
    value = row[column].strip()
    return None if value in ("", "?") else float(value)


def print_estimate(label, unit, rows, column):
    values = [
        value for row in rows
        if (value := numeric_value(row, column)) is not None
    ]
    if not values:
        print(f"{label}: no historical measurements available.")
        return
    print(f"{label}: about {median(values):,.0f} {unit}.")
    if len(values) >= 2:
        low, _, high = quantiles(values, n=4, method="inclusive")
        print(
            f"  The middle half of {len(values)} historical measurements "
            f"fell between {low:,.0f} and {high:,.0f} {unit}."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kloc", type=float,
        help="estimated project size in thousands of lines of code",
    )
    args = parser.parse_args()
    if args.kloc is not None and (not math.isfinite(args.kloc) or args.kloc <= 0):
        parser.error("--kloc must be a finite positive number")

    with DATA.open(newline="", encoding="utf-8") as data_file:
        rows = list(csv.DictReader(data_file))

    if args.kloc is None:
        print(
            f"No project details were supplied. These planning estimates use "
            f"the medians across all {len(rows)} historical NASA projects."
        )
    else:
        target = math.log(args.kloc)
        sized_projects = [
            (abs(math.log(size) - target), row)
            for row in rows
            if (size := numeric_value(row, "Kloc+")) is not None and size > 0
        ]
        sized_projects.sort(key=lambda project: project[0])
        rows = [row for _, row in sized_projects[:NEIGHBOR_COUNT]]
        print(
            f"For a project of {args.kloc:g} thousand lines of code, these "
            f"estimates use the medians of the {len(rows)} historical NASA "
            f"projects closest in relative size."
        )

    print_estimate("Budget for software effort", "staff-months", rows, "Effort-")
    print_estimate("QA should plan for", "defects", rows, "Defects-")


if __name__ == "__main__":
    main()
