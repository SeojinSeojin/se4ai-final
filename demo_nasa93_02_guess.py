"""Estimate effort and defects when a proposal has no known attributes."""

from pathlib import Path
from statistics import median, quantiles

import ezr


def main():
    data = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    projects = ezr.Tbl(ezr.csv(str(data)))
    outcomes = {column.txt: column.at for column in projects.y}

    print("No size or other proposal details were supplied. These initial estimates")
    print("assume the proposal is typical of the historical NASA projects.")

    for name, label, unit in (
        ("Effort-", "Budget", "staff-months"),
        ("Defects-", "QA planning", "defects"),
    ):
        at = outcomes[name]
        values = [row[at] for row in projects.rows if row[at] != "?"]
        low, _, high = quantiles(values, method="inclusive")
        print(f"{label}: plan for about {median(values):,.0f} {unit}.")
        print(f"  The middle half of {len(values)} historical projects ranged "
              f"from {low:,.0f} to {high:,.0f} {unit}.")

    print("To turn the defect estimate into a tester headcount, use your team's")
    print("defect-handling capacity and the time available for testing.")


if __name__ == "__main__":
    main()
