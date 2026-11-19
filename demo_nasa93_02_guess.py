"""Estimate effort and defects from historical NASA software projects."""

import argparse
import math
from pathlib import Path
from statistics import median

import ezr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kloc", type=float, help="proposed project size in thousands of lines of code"
    )
    args = parser.parse_args()
    if args.kloc is not None and (not math.isfinite(args.kloc) or args.kloc <= 0):
        parser.error("--kloc must be a positive finite number")

    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    projects = ezr.Tbl(ezr.csv(str(path)))
    size = projects.cols[projects.names.index("Kloc+")]
    rows = projects.rows
    if args.kloc is None:
        print(f"No project size was supplied. These estimates use all {len(rows)} "
              "historical NASA projects as a starting point.")
    else:
        # Size is available at proposal time even though MOOT marks it as a goal.
        # Effort and defects are never used to select comparable projects.
        sized = [row for row in rows if row[size.at] != "?"]
        rows = sorted(sized, key=lambda row: (ezr.gap(size, args.kloc, row[size.at]),
                                              abs(args.kloc - row[size.at])))[:10]
        print(f"For a project of {args.kloc:g} thousand lines of code, these "
              f"estimates use the {len(rows)} closest historical projects by size.")

    effort, defects = (
        median(row[at] for row in rows if row[at] != "?")
        for at in map(projects.names.index, ("Effort-", "Defects-"))
    )
    print(f"Budget about {math.ceil(effort):,} staff-months of software effort.")
    print(f"QA should plan for about {math.ceil(defects):,} defects.")
    print("These are the middle historical values, rounded up. "
          "Tester headcount also depends on testing time and defects handled per tester.")
    if args.kloc is None:
        print("For an estimate based on project size, pass --kloc with the proposed "
              "size in thousands of lines of code.")


if __name__ == "__main__":
    main()
