"""Give a first-pass estimate when the proposed project has no profile yet."""

from math import ceil
from pathlib import Path
from statistics import median, quantiles

import ezr


def historical_summary(projects, target):
    column = next(column for column in projects.y if column.txt == target)
    values = [row[column.at] for row in projects.rows if row[column.at] != "?"]
    lower, _, upper = quantiles(values, method="inclusive")
    return median(values), lower, upper


def main():
    data = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    projects = ezr.Tbl(ezr.csv(str(data)))
    effort, effort_low, effort_high = historical_summary(projects, "Effort-")
    defects, defects_low, defects_high = historical_summary(projects, "Defects-")

    print(f"Budget {ceil(effort):,} staff-months as a starting estimate.")
    print(f"QA should plan for about {defects:,.0f} defects.")
    print()
    print(f"With no details supplied for the proposal, these estimates use the "
          f"medians of {len(projects.rows)} historical NASA software projects.")
    print(f"The middle half of past effort estimates spans {effort_low:,.1f} to "
          f"{effort_high:,.1f} staff-months.")
    print(f"The middle half of past defect counts spans {defects_low:,.0f} to "
          f"{defects_high:,.0f} defects.")


if __name__ == "__main__":
    main()
