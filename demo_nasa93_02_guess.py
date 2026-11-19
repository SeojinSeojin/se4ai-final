"""Estimate effort and defects for a proposed NASA software project."""

import argparse
from math import isfinite
from statistics import median

from demo_marketing_02_guess import find_neighbors
from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, load_moot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kloc", type=float, help="estimated size in thousands of lines of code")
    args = parser.parse_args()
    if args.kloc is not None and (not isfinite(args.kloc) or args.kloc <= 0):
        parser.error("--kloc must be a finite positive number")

    projects = [row for _, row in load_moot(DATA) if EFFORT in row and DEFECTS in row]
    if args.kloc is None:
        print("With no project size supplied, use the NASA93 historical baseline.")
    else:
        sized = [row for row in projects if SIZE in row]
        projects = find_neighbors(sized, (SIZE,), neighbors=10)({SIZE: args.kloc})
        print(f"For a proposal of {args.kloc:,g} thousand lines of code, "
              f"use the {len(projects)} closest NASA93 projects by size.")

    if not projects:
        print("No comparable projects have both effort and defects recorded.")
        return

    effort = median(row[EFFORT] for row in projects)
    defects = median(row[DEFECTS] for row in projects)
    print(f"Budget about {effort:,.0f} staff-months of software effort.")
    print(f"QA should plan for about {defects:,.0f} defects.")
    print(f"Both planning figures are medians from {len(projects)} past projects.")


if __name__ == "__main__":
    main()
