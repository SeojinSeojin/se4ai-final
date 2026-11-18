"""Estimate effort and defects when a proposal has no project details."""

from pathlib import Path
from statistics import median, quantiles

import ezr


def estimate(rows, column):
    """Return the median, middle-half bounds, and observed count."""
    values = [row[column] for row in rows if row[column] != "?"]
    lower, _, upper = quantiles(values, n=4, method="inclusive")
    return median(values), lower, upper, len(values)


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    projects = ezr.Tbl(ezr.csv(str(path)))
    targets = {column.txt: column.at for column in projects.y}
    effort, effort_low, effort_high, effort_count = estimate(
        projects.rows, targets["Effort-"]
    )
    defects, defects_low, defects_high, defects_count = estimate(
        projects.rows, targets["Defects-"]
    )

    print("With no details about the proposal, assume it is typical of the ")
    print("NASA software projects in this dataset and use the historical medians.")
    print(f"Budget about {effort:,.0f} staff-months as a starting estimate.")
    print(
        f"The middle half of {effort_count} historical effort values ranged "
        f"from {effort_low:,.0f} to {effort_high:,.0f} staff-months."
    )
    print(f"Have QA plan for about {defects:,.0f} defects.")
    print(
        f"The middle half of {defects_count} historical defect counts ranged "
        f"from {defects_low:,.0f} to {defects_high:,.0f} defects."
    )
    print("To turn the defect estimate into a tester count, use your team's "
          "testing throughput and the time available for QA.")


if __name__ == "__main__":
    main()
