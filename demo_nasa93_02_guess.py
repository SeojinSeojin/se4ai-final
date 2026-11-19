"""Estimate a proposed project's effort and defects from NASA93 history."""

from pathlib import Path
from statistics import median

import ezr
from demo_marketing_02_guess import neighbor_matches


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    source = ezr.csv(str(path))
    names = next(source)
    history = list(enumerate(source, start=1))

    # Use size as the sole input for an example with an early size estimate.
    size = "Kloc+"
    size_column = names.index(size)
    assumed_size = 25
    proposal = ["?"] * len(names)
    proposal[size_column] = assumed_size
    references = [(number, row) for number, row in history if row[size_column] != "?"]

    print("With no size or ratings supplied, start with the NASA93 historical medians.")
    print(f"For comparison, a project estimated at {assumed_size:,} thousand lines "
          "of code can use the median of its closest historical matches by size.")

    for target, question, unit, decimals in (
        ("Effort-", "How much effort should I budget?", "staff-months", 1),
        ("Defects-", "How many defects should QA expect?", "recorded defects", 0),
    ):
        column = names.index(target)
        known = [row[column] for _, row in history if row[column] != "?"]
        _, _, matches = next(neighbor_matches(
            names, references, [(0, proposal)], (size,), target,
        ))
        outcomes = [row[column] for _, row in matches]

        print(f"\n{question}")
        print(f"  Planning baseline from {len(known)} projects "
              f"is {median(known):,.{decimals}f} {unit}.")
        print(f"  At {assumed_size:,} thousand lines, the estimate is "
              f"{median(outcomes):,.{decimals}f} {unit}. "
              f"The {len(outcomes)} closest projects ranged from "
              f"{min(outcomes):,.{decimals}f} to {max(outcomes):,.{decimals}f} {unit}.")


if __name__ == "__main__":
    main()
