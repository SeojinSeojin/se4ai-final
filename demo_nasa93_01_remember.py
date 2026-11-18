"""Find historical trade-offs and size-based budget benchmarks for NASA93."""

import csv
from math import log1p
from pathlib import Path
from statistics import median

from demo_marketing_01_remember import cluster, percentiles, read_customers


DATA = Path(__file__).with_name("data") / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"


def print_shortlist(projects):
    goals = (SIZE, EFFORT, DEFECTS)
    complete = [(project, row) for project, row in projects
                if all(row[goal] is not None for goal in goals)]
    print("1. Which projects delivered the best balance of size, effort and defects?")
    if not complete:
        print("No projects have all three outcomes recorded.")
        return

    points = [tuple(row[goal] if goal.endswith("+") else -row[goal] for goal in goals)
              for _, row in complete]
    ranks = [percentiles(column) for column in zip(*points)]
    frontier = [
        (sum(rank[value] for rank, value in zip(ranks, point)), project, row)
        for (project, row), point in zip(complete, points)
        if not any(other != point and all(a >= b for a, b in zip(other, point))
                   for other in points)
    ]
    print(f"Compared {len(complete)} of {len(projects)} projects with all three outcomes.")
    print(f"Showing up to five of {len(frontier)} projects for which no peer matched or")
    print("beat all three outcomes and improved at least one. The order gives equal")
    print("weight to percentile ranks for more code, less effort and fewer defects.")
    print(f"{'Project ID':>10}  {'1,000 lines':>12}  {'Staff-months':>13}  {'Defects':>9}")
    for _, project, row in sorted(frontier, key=lambda item: -item[0])[:5]:
        print(f"{project:>10}  {row[SIZE]:12,.1f}  {row[EFFORT]:13,.1f}  {row[DEFECTS]:9,.0f}")


def typical(rows, field):
    values = [row[field] for row in rows if row[field] is not None]
    return f"{median(values):,.1f}" if values else "unavailable"


def print_budget_groups(projects):
    sized = [row for _, row in projects if row[SIZE] is not None]
    print("\n2. What project types can we budget for differently?")
    if not sized:
        print("No projects have a recorded software size.")
        return

    points = [(log1p(row[SIZE]),) for row in sized]
    groups = cluster(points, min(4, len(set(points))))
    groups.sort(key=lambda group: median(points[i][0] for i in group))
    names = ("Small", "Medium", "Large", "Very large") if len(groups) == 4 else (
        f"Size band {i}" for i in range(1, len(groups) + 1)
    )

    print(f"Grouped {len(sized)} of {len(projects)} projects by delivered software size.")
    print("Use your estimated size to find a comparable band. Its median staff-months")
    print("give a starting budget and its median defect count helps plan test and fix work.")
    print("Size ranges are historical and shown in thousands of lines of code.")
    for name, group in zip(names, groups):
        rows = [sized[i] for i in group]
        sizes = [row[SIZE] for row in rows]
        print(f"  {name} ({len(rows)} projects, {min(sizes):g}–{max(sizes):g})"
              f"  |  Median staff-months {typical(rows, EFFORT)}"
              f"  |  Median defects {typical(rows, DEFECTS)}")


def main():
    # The shared reader drops ignored columns. Use idX only as a lookup label.
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        ids = [row["idX"].strip() for row in csv.DictReader(source)]
    projects = [(project, row) for project, (_, row) in zip(ids, read_customers(DATA))]
    print_shortlist(projects)
    print_budget_groups(projects)


if __name__ == "__main__":
    main()
