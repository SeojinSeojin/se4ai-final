"""Estimate effort and defects for a proposed software project."""

from argparse import ArgumentParser
from math import ceil, isfinite
from pathlib import Path
from statistics import median

import ezr
from demo_marketing_02_guess import fit, guess
from demo_nasa93_01_remember import DRIVERS, RATINGS


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--kloc", type=float, help="Estimated thousands of lines of code")
    for field, label in DRIVERS.items():
        parser.add_argument(f"--{field}", choices=RATINGS, help=label)
    args = parser.parse_args()
    if args.kloc is not None and (not isfinite(args.kloc) or args.kloc <= 0):
        parser.error("--kloc must be a finite positive number")

    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    source = ezr.csv(str(path))
    names = next(source)
    # A proposed size can be used as an input when the caller supplies it.
    names[names.index("Kloc+")] = "Kloc"
    profile = {"Kloc": args.kloc, **{field: getattr(args, field) for field in DRIVERS}}
    profile = {field: value for field, value in profile.items() if value is not None}
    table = fit(names, list(source), tuple(profile), ("Effort-", "Defects-"))

    if profile:
        print("Estimates use the average from up to 25 historical projects closest "
              "on the details supplied.")
        effort, defects = (guess(table, list(profile.values()), target) for target in table.y)
    else:
        print(f"No proposal details were supplied. These starting estimates use "
              f"the medians from {len(table.rows)} historical NASA software projects.")
        effort, defects = (
            median(row[target.at] for row in table.rows if row[target.at] != "?")
            for target in table.y
        )

    print(f"Starting development budget: {ceil(effort):,} staff-months.")
    print(f"QA planning estimate: about {round(defects):,} defects.")


if __name__ == "__main__":
    main()
