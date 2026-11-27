"""Estimate effort and defects from similar completed NASA projects."""

from math import ceil
from statistics import median

from demo_marketing_02_guess import make_neighbor_finder
from demo_nasa93_01_remember import (
    DATA, DEFECTS, EFFORT, HIGH_COMPLEXITY, OTHER_COMPLEXITY, SIZE, read_moot,
)


def main():
    projects = []
    for record, row in enumerate(read_moot(DATA), start=1):
        complexity = (row["cplx"] or "").strip()
        higher = int(complexity in HIGH_COMPLEXITY)
        projects.append(dict(
            row, record=record,
            higher_complexity=higher if complexity in HIGH_COMPLEXITY | OTHER_COMPLEXITY else None,
        ))

    # Use only the first record's planning inputs for the example proposal.
    proposal, *history = projects
    print("No proposal details were supplied. This example uses the first NASA93 project's")
    print(f"planning profile of {proposal[SIZE]:g} thousand lines of code and high complexity.")
    print("That project's actual effort and defects are excluded from the estimates.")

    features = (SIZE, "higher_complexity")
    for target, label, unit in (
        (EFFORT, "Budget", "staff-months"),
        (DEFECTS, "QA planning", "defects"),
    ):
        find_neighbors = make_neighbor_finder(history, features, target)
        outcomes = [value for _, _, value in find_neighbors(proposal)]
        print(f"{label}: plan for about {ceil(median(outcomes)):,} {unit}.")
        print(f"  Among the {len(outcomes)} closest past projects, "
              f"recorded outcomes ranged from {min(outcomes):,g} to {max(outcomes):,g} {unit}.")

    print("The defect estimate gives QA a workload to plan for. Tester headcount also")
    print("depends on the test schedule and how much work each tester can handle.")


if __name__ == "__main__":
    main()
