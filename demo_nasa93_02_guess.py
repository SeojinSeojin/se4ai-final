"""Estimate effort and defects for a proposed NASA software project."""

from argparse import ArgumentParser
from math import isfinite
from statistics import median

from demo_marketing_02_guess import similar_customers
from demo_nasa93_01_remember import read_projects


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--kloc", type=float, help="planned size in thousands of lines of code")
    args = parser.parse_args()
    if args.kloc is not None and (not isfinite(args.kloc) or args.kloc <= 0):
        parser.error("--kloc must be a positive, finite number")

    projects = list(read_projects())
    if args.kloc is None:
        print("With no project details supplied, use the historical medians as a starting point.")
    else:
        sized = [row for row in projects if row["Kloc"] is not None]
        if sized:
            projects, = similar_customers(sized, [{"Kloc": args.kloc}], ("Kloc",), 10)
            print(f"For a planned size of {args.kloc:g} thousand lines of code, use the")
            print(f"medians from the {len(projects)} historical projects closest in size.")
        else:
            print("Historical project sizes are unavailable. Using the overall medians.")

    for target, message, units, decimals in (
        ("Effort", "Software budget", "staff-months", 1),
        ("Defects", "QA planning", "defects", 0),
    ):
        values = [row[target] for row in projects if row[target] is not None]
        if values:
            print(f"{message} — about {median(values):,.{decimals}f} {units}"
                  f" (based on {len(values)} historical projects).")
        else:
            print(f"{message} — no historical {units} available to estimate from.")


if __name__ == "__main__":
    main()
