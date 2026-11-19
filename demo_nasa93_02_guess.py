"""Estimate effort and defects for a proposed NASA software project."""

from heapq import nsmallest
from statistics import median

from demo_nasa93_01_remember import DEFECTS, EFFORT, SIZE, read_projects


def main():
    # Replace this example with the proposal's estimated size in thousands of lines.
    proposed_size = 25
    projects = list(read_projects())
    print(f"Planning assumption for the new project: {proposed_size:,g} thousand lines of code.")
    print("Each estimate uses up to seven past projects closest in size with that outcome recorded.")

    for question, outcome, unit in (
        ("How much effort should I budget?", EFFORT, "staff-months"),
        ("How many defects should QA plan for?", DEFECTS, "defects"),
    ):
        similar = nsmallest(
            7,
            (p for p in projects if p[SIZE] is not None and p[outcome] is not None),
            key=lambda p: abs(p[SIZE] - proposed_size),
        )
        print(f"\n{question}")
        if similar:
            values = [p[outcome] for p in similar]
            print(f"Plan for about {median(values):,g} {unit}.")
            print(f"The {len(values)} comparable projects recorded "
                  f"{min(values):,g} to {max(values):,g} {unit}.")
        else:
            print("The dataset has no projects with both size and this outcome recorded.")


if __name__ == "__main__":
    main()
