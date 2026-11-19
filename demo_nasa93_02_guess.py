"""Estimate software effort and defects from historical NASA projects."""

import argparse
import csv
import math
from pathlib import Path
from statistics import median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
NEIGHBORS = 10


def read_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        projects = []
        for row in reader:
            project = {}
            for header, raw_value in row.items():
                name = header.strip()
                value = raw_value.strip()
                if name.endswith("X") or value in {"?", ""}:
                    continue
                project[name] = float(value) if name[0].isupper() else value
            projects.append(project)
    return projects


def comparable_outcomes(projects, outcome, planned_size):
    eligible = [project for project in projects if outcome in project]
    if planned_size is not None:
        eligible = [project for project in eligible if project.get(SIZE, 0) > 0]
        # Compare size ratios so doubling and halving count as equally distant.
        log_size = math.log(planned_size)
        eligible.sort(key=lambda project: abs(math.log(project[SIZE]) - log_size))
        eligible = eligible[:NEIGHBORS]
    return [project[outcome] for project in eligible]


def report(label, unit, values):
    if not values:
        print(f"{label} — no eligible historical records.")
        return
    print(f"{label} — about {median(values):,.0f} {unit} "
          f"(median of {len(values)} historical projects).")
    if len(values) > 1:
        lower, _, upper = quantiles(values, method="inclusive")
        print(f"  The middle half of historical outcomes was "
              f"{lower:,.0f}–{upper:,.0f} {unit}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kloc", type=float, help="planned size in thousands of lines of code")
    args = parser.parse_args()
    if args.kloc is not None and (not math.isfinite(args.kloc) or args.kloc <= 0):
        parser.error("--kloc must be a finite positive number")

    projects = read_projects()
    if args.kloc is None:
        print("No project details were supplied, so these preliminary estimates use "
              "the full NASA project history.")
    else:
        print(f"For a planned size of {args.kloc:,.4g} thousand lines of code, "
              f"each estimate uses up to {NEIGHBORS} historical projects closest in size.")

    report("Staff budget", "staff-months", comparable_outcomes(projects, "Effort-", args.kloc))
    report("QA workload", "defects", comparable_outcomes(projects, "Defects-", args.kloc))
    print("Tester headcount depends on the time available and how many defects a tester "
          "can handle in that time.")


if __name__ == "__main__":
    main()
