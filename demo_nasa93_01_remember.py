"""Find NASA93 benchmark projects and historical budget groups."""

from pathlib import Path
from statistics import median

import ezr


TRAITS = {
    "cplx": "product complexity",
    "rely": "required reliability",
    "pmat": "process maturity",
    "data": "database size rating",
}
RATINGS = {"l": "low", "n": "nominal", "h": "high", "vh": "very high", "xh": "extra high"}


def dominates(other, project, goals):
    """Compare raw outcomes in their preferred directions."""
    changes = [
        (other[col.at] - project[col.at]) * (1 if col.goal else -1)
        for col in goals
    ]
    return min(changes) >= 0 and max(changes) > 0


def budget_groups(table, node, conditions=()):
    if not node.kids:
        yield ", ".join(conditions), node.rows
        return

    trait = TRAITS.get(table.names[node.at], table.names[node.at])
    rating = RATINGS.get(node.v, node.v)
    for child, match in zip(node.kids, ("is", "differs from")):
        yield from budget_groups(table, child, (*conditions, f"{trait} {match} {rating}"))


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    projects = ezr.Tbl(ezr.csv(str(path)))
    project_id = projects.names.index("idX")
    size, effort, defects = (projects.names.index(name)
                             for name in ("Kloc+", "Effort-", "Defects-"))
    rows = [row for row in projects.rows if all(row[col.at] != "?" for col in projects.y)]

    print("Which past projects delivered the most software for the least effort and fewest bugs?")
    print(f"{len(rows)} of {len(projects.rows)} projects have all three outcomes.")
    if not rows:
        return
    table = ezr.clone(projects, rows)
    frontier = [
        row for row in rows
        if not any(dominates(other, row, table.y) for other in rows)
    ]
    ranked = sorted(frontier, key=lambda row: (ezr.ydist(table, row), row[project_id]))
    print(f"{len(frontier)} projects are on the trade-off frontier. For each one, "
          "no other project matched or improved all three outcomes and improved at least one.")
    print("Five benchmarks closest to the high-output, low-effort, low-defect ideal. "
          "The three outcomes get equal weight after scaling.")
    print("Project ID | Thousands of lines | Staff-months | Recorded defects")
    for row in ranked[:5]:
        print(f"{row[project_id]:>10} | {row[size]:>18,.1f} | "
              f"{row[effort]:>12,.1f} | {row[defects]:>16,}")

    print("\nWhat project types can we budget for differently?")
    print("Groups use ratings available during estimating. The historical outcomes guided "
          "the choice of splits. Use the median effort as a starting point and the "
          "observed range to see how widely effort varied.")
    original_leaf = ezr.the.Leaf
    try:
        ezr.the.Leaf = 15
        tree = ezr.tree(table, rows)
    finally:
        ezr.the.Leaf = original_leaf

    for label, group in budget_groups(table, tree):
        efforts = [row[effort] for row in group]
        typical_size = median(row[size] for row in group)
        typical_defects = median(row[defects] for row in group)
        print(f"- {label.capitalize()} ({len(group)} projects)")
        print(f"  Median effort {median(efforts):,.1f} staff-months "
              f"(observed {min(efforts):,.1f}–{max(efforts):,.1f}). "
              f"Median size {typical_size:,.1f} thousand lines and "
              f"{typical_defects:,.0f} recorded defects.")
    if len(rows) < len(projects.rows):
        print(f"{len(projects.rows) - len(rows)} projects with incomplete outcomes were left out.")


if __name__ == "__main__":
    main()
