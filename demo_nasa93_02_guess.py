"""Estimate software effort and defects from NASA project history."""

import argparse
import csv
import math
from pathlib import Path
from statistics import median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
NEIGHBORS = 15


def load_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        columns = [name.strip() for name in next(reader)]
        projects = []
        for cells in reader:
            project = {}
            for name, cell in zip(columns, cells):
                if name.endswith("X"):
                    continue
                value = cell.strip()
                if value in {"?", ""}:
                    project[name] = None
                else:
                    project[name] = float(value) if name[0].isupper() else value
            projects.append(project)
    return projects


def historical_values(projects, target, size):
    observed = [project for project in projects if project[target] is not None]
    if size is not None:
        sized = [project for project in observed if (project["Kloc+"] or 0) > 0]
        # Compare proportional size differences so doubling and halving are equally close.
        sized.sort(key=lambda project: abs(math.log(project["Kloc+"]) - math.log(size)))
        observed = sized[:NEIGHBORS]
    return [project[target] for project in observed]


def print_estimate(question, answer, unit, values):
    print(question)
    if not values:
        print("  No historical records are available for this estimate.")
        return
    print(f"  {answer} about {median(values):,.0f} {unit}.")
    if len(values) >= 2:
        low, _, high = quantiles(values, n=4, method="inclusive")
        print(f"  The middle half of {len(values)} historical results ran from "
              f"{low:,.0f} to {high:,.0f} {unit}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kloc", type=float, help="estimated size in thousands of lines of code")
    args = parser.parse_args()
    if args.kloc is not None and (not math.isfinite(args.kloc) or args.kloc <= 0):
        parser.error("--kloc must be a finite number greater than zero")

    projects = load_projects()
    if args.kloc is None:
        print("No proposal details were supplied, so these starting estimates use "
              "the median across the available NASA project records.")
    else:
        print(f"For a proposal of {args.kloc * 1000:,.0f} lines of code, these estimates "
              f"use the median of up to {NEIGHBORS} past projects closest in size.")
    print()
    print_estimate("How much effort should I budget?", "Budget", "staff-months",
                   historical_values(projects, "Effort-", args.kloc))
    print()
    print_estimate("How many defects should QA expect?", "Plan for", "defects",
                   historical_values(projects, "Defects-", args.kloc))
    print("  To turn that defect estimate into a tester count, QA also needs "
          "the test schedule and an estimate of how much work each tester can handle.")


if __name__ == "__main__":
    main()
