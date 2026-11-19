"""Report historical project trade-offs and budget reference groups."""

from collections import Counter
from pathlib import Path
from statistics import median

import ezr


RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}
DRIVERS = {
    "cplx": "product complexity",
    "rely": "required reliability",
    "apex": "application experience",
    "data": "database size rating",
}


def dominates(left, right, goals):
    """True when left improves one outcome without worsening any."""
    improvements = [
        (left[col.at] - right[col.at]) * (1 if col.goal else -1)
        for col in goals
    ]
    return min(improvements) >= 0 and max(improvements) > 0


def report_projects(table, complete, project_id, size, effort, defects):
    frontier = [
        row for row in complete
        if not any(dominates(other, row, table.y) for other in complete)
    ]
    ranked = sorted(frontier, key=lambda row: ezr.ydist(table, row))
    print("\nWhich projects delivered the best trade-offs?")
    print("Top five compromises, giving equal weight to more code, less effort,")
    print("and fewer defects after scaling each outcome against the historical data.")
    print(f"{'Project':>7} {'1,000 lines':>12} {'Staff-months':>14} {'Defects':>10}")
    for row in ranked[:5]:
        print(f"{row[project_id]:>7} {row[size]:>12,.1f}"
              f" {row[effort]:>14,.1f} {row[defects]:>10,}")

    print(f"\n{len(frontier)} projects are on the trade-off frontier. For each one,")
    print("no other project improved an outcome while matching or beating the other two.")
    print("Project IDs on that frontier:")
    print(", ".join(str(row[project_id]) for row in sorted(
        frontier, key=lambda row: row[project_id]
    )))


def budget_groups(table, node, conditions=()):
    """Describe the project ratings that route a project to each leaf."""
    if not node.kids:
        yield ", ".join(conditions) or "All projects", node.rows
        return
    col = table.cols[node.at]
    driver = DRIVERS.get(col.txt, col.txt)
    value = RATINGS.get(node.v, node.v)
    comparisons = ("at or below", "above") if isinstance(col, ezr.Num) else (
        "rated", "rated anything other than"
    )
    for child, comparison in zip(node.kids, comparisons):
        yield from budget_groups(table, child, (*conditions, f"{driver} {comparison} {value}"))


def report_budgets(table, complete, project_id, size, effort, defects):
    # A minimum of 14 projects gives each group's budget figures a historical base.
    ezr.the.Leaf = 14
    groups = list(budget_groups(table, ezr.tree(table, complete)))
    print(f"\n{len(groups)} project types for budgeting")
    print("The groups use project ratings to distinguish historical outcomes.")
    print("For a new project, match its ratings and use the historical median effort")
    print("as a starting point. The observed effort range shows how widely costs varied.")
    print("Median code size and defects give context for that budget.")
    for name, rows in sorted(groups, key=lambda group: median(
        row[effort] for row in group[1]
    )):
        efforts = [row[effort] for row in rows]
        print(f"\n{name.capitalize()} ({len(rows)} projects)")
        print(f"  Effort: {median(efforts):,.1f} staff-months median"
              f" (observed range {min(efforts):,.1f} to {max(efforts):,.1f})")
        print(f"  Median size: {median(row[size] for row in rows):,.1f} thousand lines"
              f" | Median defects: {median(row[defects] for row in rows):,.1f}")
        print("  Projects: " + ", ".join(str(row[project_id]) for row in rows))


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    project_id, size, effort, defects = (
        table.names.index(name) for name in ("idX", "Kloc+", "Effort-", "Defects-")
    )
    complete = [row for row in table.rows if all(row[col.at] != "?" for col in table.y)]
    print(f"NASA software project history ({len(table.rows)} projects)")
    id_counts = Counter(row[project_id] for row in table.rows)
    for identifier, count in id_counts.items():
        if count > 1:
            print(f"Project ID {identifier} appears on {count} records. Each record is counted.")
    if len(complete) != len(table.rows):
        print(f"{len(table.rows) - len(complete)} projects lack a recorded outcome"
              " and are excluded from the analysis.")
    if complete:
        report_projects(table, complete, project_id, size, effort, defects)
        report_budgets(table, complete, project_id, size, effort, defects)


if __name__ == "__main__":
    main()
