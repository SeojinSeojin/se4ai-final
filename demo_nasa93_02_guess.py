"""Estimate a proposed software project's effort and defects from NASA93."""

from argparse import ArgumentParser
from heapq import nsmallest
from math import isfinite, log

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, read_customers, typical


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--kloc", type=float, help="estimated size in thousands of lines of code")
    args = parser.parse_args()
    if args.kloc is not None and (not isfinite(args.kloc) or args.kloc <= 0):
        parser.error("--kloc must be a finite number greater than zero")

    projects = [row for _, row in read_customers(DATA)]
    if args.kloc is None:
        print("No project size was supplied. Use these NASA93 medians as a starting point.")
    else:
        size = log(args.kloc)
        projects = nsmallest(
            10, (row for row in projects if row[SIZE] is not None and row[SIZE] > 0),
            key=lambda row: abs(log(row[SIZE]) - size),
        )
        print(f"For an estimated {args.kloc:g} thousand lines of code,")
        print(f"using the medians from the {len(projects)} closest NASA93 projects by size:")

    for label, field, unit in (
        ("Staffing budget", EFFORT, "staff-months"),
        ("QA planning estimate", DEFECTS, "defects"),
    ):
        estimate = typical(projects, field)
        count = sum(row[field] is not None for row in projects)
        if count:
            print(f"{label}: about {estimate} {unit} ({count} historical projects).")
        else:
            print(f"{label}: no historical {unit} recorded for these projects.")


if __name__ == "__main__":
    main()
