"""Report historical software delivery trade-offs and budget reference groups."""

from collections import Counter
from pathlib import Path
from statistics import median

import ezr


FACTORS = {
    "cplx": "product complexity",
    "rely": "required reliability",
    "pmat": "process maturity",
    "data": "database size",
}
RATINGS = {"h": "high", "n": "nominal"}


def groups(table, node, rules=()):
    """Yield each group with the project characteristics that define it."""
    if not node.kids:
        yield node, rules
        return
    factor = table.names[node.at]
    label = FACTORS.get(factor, factor)
    rating = RATINGS.get(node.v, node.v)
    yield from groups(table, node.kids[0], (*rules, f"{rating} {label}"))
    yield from groups(table, node.kids[1], (*rules, f"{label} outside the {rating} rating"))


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    project = table.names.index("idX")
    size, effort, defects = (table.names.index(name) for name in ("Kloc+", "Effort-", "Defects-"))
    complete = [row for row in table.rows if all(row[col.at] != "?" for col in table.y)]
    scored = ezr.clone(table, complete)
    id_counts = Counter(row[project] for row in table.rows)
    labels = {
        id(row): (f"{row[project]} (record {record})" if id_counts[row[project]] > 1
                  else str(row[project]))
        for record, row in enumerate(table.rows, start=1)
    }

    print(f"Which projects delivered the most software for the effort and bugs? ({len(table.rows)} projects)")
    if not complete:
        print("There are no projects with all three outcomes recorded.")
        return
    if len(complete) < len(table.rows):
        print(f"Outcome comparisons use the {len(complete)} projects with all three outcomes recorded.")

    # Negate the maximized goal so smaller values are better in every comparison.
    outcomes = [((-row[size], row[effort], row[defects]), row) for row in complete]
    frontier = [
        row for values, row in outcomes
        if not any(other != values and all(a <= b for a, b in zip(other, values))
                   for other, _ in outcomes)
    ]
    shortlist = sorted(frontier, key=lambda row: ezr.ydist(scored, row))[:10]
    print(f"{len(frontier)} projects are on the trade-off frontier. For each one,")
    print("any project that improves one outcome gives up ground on another.")
    print("The top 10 below give equal weight to size, effort, and defects after scaling.")
    print(f"{'Project ID':>16} {'1,000s of lines':>16} {'Staff-months':>14} {'Defects':>10}")
    for row in shortlist:
        print(f"{labels[id(row)]:>16} {row[size]:>16,g} {row[effort]:>14,g} {row[defects]:>10,g}")

    print("\nProject types for budget planning")
    print("Use the ratings available at planning time to pick a reference group.")
    print("Use its median effort as a starting point and its observed range to see")
    print("how far past staffing costs varied. The groups were fitted to past outcomes.")
    old_leaf = ezr.the.Leaf
    try:
        ezr.the.Leaf = 15
        tree = ezr.tree(scored, complete)
    finally:
        ezr.the.Leaf = old_leaf

    for node, rules in groups(scored, tree):
        members = [row for row in table.rows if ezr.leaf(tree, row) is node]
        sizes, efforts, bugs = ([row[i] for row in members if row[i] != "?"]
                                 for i in (size, effort, defects))
        print(f"\n- {', '.join(rules).capitalize() or 'All projects'} ({len(members)} projects)")
        print(f"  Median effort {median(efforts):,.1f} staff-months "
              f"(observed {min(efforts):,.1f} to {max(efforts):,.1f}).")
        print(f"  Median size {median(sizes):,.1f} thousand lines and "
              f"median defects {median(bugs):,.0f}.")
        print("  Project IDs " + ", ".join(labels[id(row)] for row in members))


if __name__ == "__main__":
    main()
