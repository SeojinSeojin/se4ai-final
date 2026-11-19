"""Estimate software effort and defects from archived NASA projects."""

from argparse import ArgumentParser

import ezr
from demo_marketing_02_guess import NEIGHBORS, estimate


def main():
    source = ezr.csv("data/nasa93dem.csv")
    header = next(source)
    history = list(source)
    targets = ("Effort-", "Defects-")
    # Estimated size is available at proposal time, so use it to find peers.
    inputs = tuple(name for name in header if not name.endswith("X") and name not in targets)

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--kloc", type=float, help="planned size in thousands of lines of code")
    args = parser.parse_args()
    project = ["?"] * len(header)
    if args.kloc is None:
        print(f"No proposal details supplied. These starting estimates use all {len(history)} past projects.")
    else:
        if not 0 <= args.kloc < float("inf"):
            parser.error("--kloc must be finite and nonnegative")
        project[header.index("Kloc+")] = args.kloc
        print(f"For a proposal of {args.kloc:g} thousand lines of code, these estimates use "
              f"the {min(NEIGHBORS, len(history))} past projects closest in size.")

    effort, defects = estimate(header, history, project, inputs, targets)
    print(f"Budget planning estimate: {effort:,.0f} staff-months of development effort.")
    print(f"QA planning estimate: about {defects:,.0f} defects.")
    print("Both figures are historical averages. To turn the defect estimate into a tester "
          "headcount, use your team's testing capacity and schedule.")


if __name__ == "__main__":
    main()
