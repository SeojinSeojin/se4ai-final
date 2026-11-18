"""Find historical NASA93 benchmarks and describe project types for budgeting."""

from pathlib import Path
from statistics import median

import ezr


DRIVERS = {
    "cplx": "software complexity",
    "rely": "required reliability",
    "pmat": "process maturity",
    "data": "database size rating",
}
RATINGS = {"h": "high", "n": "nominal"}


def project_types(table, node, conditions=()):
    if not node.kids:
        yield conditions, node.rows
        return
    field = table.names[node.at]
    driver = DRIVERS.get(field, field)
    rating = RATINGS.get(node.v, node.v)
    for child, label in zip(node.kids, (rating, f"outside the {rating} category")):
        yield from project_types(table, child, (*conditions, f"{driver} {label}"))


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    columns = [table.names.index(name) for name in ("Kloc+", "Effort-", "Defects-")]
    project_id = table.names.index("idX")
    complete = [row for row in table.rows if all(row[i] != "?" for i in columns)]
    if not complete:
        print("No projects have all three outcomes needed for comparison and grouping.")
        return
    if len(complete) != len(table.rows):
        print(f"Excluded {len(table.rows) - len(complete)} projects with missing outcomes.")
        table = ezr.clone(table, complete)

    # All three values are oriented so that larger is better.
    goals = [(row[columns[0]], -row[columns[1]], -row[columns[2]]) for row in complete]
    benchmarks = [
        row for row, goal in zip(complete, goals)
        if not any(other != goal and all(b >= a for a, b in zip(goal, other))
                   for other in goals)
    ]
    print(f"Which of the {len(complete)} past projects delivered the best trade-offs?")
    print(f"Showing the top {min(10, len(benchmarks))} of {len(benchmarks)} projects where")
    print("improving one outcome requires giving up ground on another. The ranking")
    print("gives equal weight to more code, less effort, and fewer defects after")
    print("putting the three measures on a common scale.")
    print(f"{'Project ID':>10} {'1,000 lines':>12} {'Staff-months':>14} {'Defects':>10}")

    for row in sorted(benchmarks, key=lambda row: ezr.ydist(table, row))[:10]:
        size, effort, defects = (row[i] for i in columns)
        print(f"{row[project_id]:>10} {size:>12,.4g} {effort:>14,.1f} {defects:>10,}")

    # Keep each budget reference group large enough to summarize.
    old_leaf = ezr.the.Leaf
    try:
        ezr.the.Leaf = 15
        tree = ezr.tree(table, complete)
    finally:
        ezr.the.Leaf = old_leaf

    print("\nProject types for budgeting")
    print("Match a new project using its planning ratings. Each type shows historical")
    print("medians for a budget starting point, alongside the observed effort range.")
    for conditions, rows in project_types(table, tree):
        size, effort, defects = (median(row[i] for row in rows) for i in columns)
        efforts = [row[columns[1]] for row in rows]
        name = ", ".join(conditions) or "All projects"
        print(f"\n{name.capitalize()} ({len(rows)} projects)")
        print(f"  Median delivery {size:,.1f} thousand lines, {effort:,.1f} staff-months, "
              f"{defects:,.1f} defects")
        print(f"  Observed effort {min(efforts):,.1f} to {max(efforts):,.1f} staff-months")


if __name__ == "__main__":
    main()
