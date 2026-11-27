"""Estimate effort and defects from historical NASA software projects."""

from argparse import ArgumentParser
from math import isfinite
from statistics import median

from demo_marketing_01_remember import load_customers
from demo_marketing_02_guess import similar_customers
from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--kloc", type=float, help="estimated size in thousands of lines of code")
    args = parser.parse_args()
    size = args.kloc
    if size is not None and (not isfinite(size) or size <= 0):
        parser.error("--kloc must be a positive, finite number")

    projects = load_customers(DATA)
    if size is None:
        print(f"No proposed project details were supplied. These starting estimates use")
        print(f"the historical medians across {len(projects)} NASA software projects.")
    else:
        # For size matching, use only historical projects with a recorded size.
        projects = [project for project in projects if project[SIZE] is not None]
        print(f"Estimates for a project of {size:g} thousand lines of code.")
        print("Each estimate uses the median from up to five projects closest in size")
        print("with a recorded result for that measure.")

    for target, question, unit in (
        (EFFORT, "How much effort should I budget?", "staff-months"),
        (DEFECTS, "How many defects should QA expect?", "defects"),
    ):
        peers = next(similar_customers(projects, [{SIZE: size}], (SIZE,), target, neighbors=5))
        print(question)
        if peers:
            estimate = median(project[target] for project in peers)
            print(f"  About {estimate:,.0f} {unit}.")
        else:
            print("  No historical results available for this estimate.")


if __name__ == "__main__":
    main()
