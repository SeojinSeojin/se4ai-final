"""Estimate effort and defects before a proposal has a project profile."""

from pathlib import Path
from statistics import median, quantiles

import ezr


def main():
    data = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    history = ezr.Tbl(ezr.csv(str(data)))
    outcomes = {col.txt: col.at for col in history.y}

    print("Initial planning estimates for the proposed software project")
    print("With no project size or other proposal details supplied, each estimate")
    print("uses the median of the available NASA project records.")

    for name, action, units in (
        ("Effort-", "Budget about", "staff-months of effort"),
        ("Defects-", "QA should plan for about", "defects"),
    ):
        at = outcomes[name]
        values = [row[at] for row in history.rows if row[at] != "?"]
        low, _, high = quantiles(values, n=4, method="inclusive")
        print(f"\n{action} {median(values):,.0f} {units}.")
        print(f"  The middle half of {len(values)} historical records ranged")
        print(f"  from {low:,.0f} to {high:,.0f} {units}.")

    print("\nTo turn the defect estimate into a tester count, use your team's")
    print("expected workload per defect, tester availability, and QA schedule.")


if __name__ == "__main__":
    main()
