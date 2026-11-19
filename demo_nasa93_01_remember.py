"""Find historical software benchmarks and budget groups for NASA93."""

from pathlib import Path
from statistics import median

import ezr


DRIVERS = {
    "cplx": "Product complexity",
    "rely": "Required reliability",
    "apex": "Team application experience",
    "data": "Database size rating",
}
RATINGS = {"vl": "very low", "l": "low", "n": "nominal", "h": "high",
           "vh": "very high", "xh": "extra high"}
GROUP_NAMES = (
    "High complexity, nominal reliability, high application experience",
    "High complexity, nominal reliability, other experience ratings",
    "High complexity, non-nominal reliability",
    "Other complexity ratings, nominal database size",
    "Other complexity ratings, non-nominal database size",
)


def tradeoffs(table, project_id):
    ranked = sorted(table.rows, key=lambda row: (ezr.ydist(table, row), row[project_id]))
    # Orient every goal so a larger value is better for the dominance comparison.
    scores = [tuple(row[col.at] if col.goal else -row[col.at] for col in table.y)
              for row in ranked]
    frontier = [row for row, score in zip(ranked, scores)
                if not any(other != score and all(a >= b for a, b in zip(other, score))
                           for other in scores)]

    print("Which projects delivered the best balance?")
    print("The shortlist gives equal weight to delivered code, low effort, and few defects")
    print("after putting them on a common scale using the historical data.")
    print(f"Top {min(8, len(frontier))} trade-off projects, from "
          f"{len(ranked)} projects with all three outcomes")
    print(f"{'Project ID':>10}  {'1,000 lines of code':>19}  {'Staff-months':>12}  {'Defects':>10}")
    for row in frontier[:8]:
        size, effort, defects = (row[col.at] for col in table.y)
        print(f"{row[project_id]:>10}  {size:>19,g}  {effort:>12,g}  {defects:>10,g}")

    print(f"\n{len(frontier)} projects offer a trade-off worth comparing. For each one,")
    print("no other project matches or beats it on all three measures and improves at least one.")
    print("Project IDs " + ", ".join(map(str, sorted(row[project_id] for row in frontier))))


def group_rules(table, node, conditions=()):
    if not node.kids:
        yield node, conditions
        return
    field = table.names[node.at]
    driver = DRIVERS.get(field, field)
    rating = RATINGS.get(node.v, node.v)
    for child, relation in zip(node.kids, ("is", "differs from")):
        yield from group_rules(table, child, (*conditions, f"{driver} {relation} {rating}"))


def budgets(table, history):
    original_leaf_size = ezr.the.Leaf
    ezr.the.Leaf = 14
    try:
        tree = ezr.tree(history, history.rows)
    finally:
        ezr.the.Leaf = original_leaf_size

    groups = {id(leaf): [] for leaf in ezr.leafs(tree)}
    for row in table.rows:
        groups[id(ezr.leaf(tree, row))].append(row)

    print(f"\nWhat project types should we budget for? ({len(table.rows)} projects)")
    print("Use the project ratings below to choose a group. The tree learned these rules")
    print("from past outcomes, with at least 14 complete projects per group.")
    print("Use the median effort as a starting budget and the observed range to gauge")
    print("how much effort varied. The medians for size and defects give testing context.")
    for (leaf, conditions), name in zip(group_rules(history, tree), GROUP_NAMES, strict=True):
        rows = groups[id(leaf)]
        outcomes = [[row[col.at] for row in rows if row[col.at] != "?"] for col in table.y]
        size, effort, defects = outcomes
        print(f"\n{name} ({len(rows)} projects)")
        print("  Match when " + ", ".join(conditions) + ".")
        print(f"  Typical effort {median(effort):,g} staff-months "
              f"(observed {min(effort):,g}–{max(effort):,g}).")
        print(f"  Typical delivery {median(size):,g} thousand lines of code "
              f"and {median(defects):,g} defects.")


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    complete = [row for row in table.rows if all(row[col.at] != "?" for col in table.y)]
    history = ezr.clone(table, complete)
    tradeoffs(history, table.names.index("idX"))
    budgets(table, history)


if __name__ == "__main__":
    main()
