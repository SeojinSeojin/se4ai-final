"""Report NASA's strongest delivery trade-offs and historical budget groups."""

from pathlib import Path
from statistics import median, quantiles

import ezr


DATA = Path(__file__).with_name("data") / "nasa93dem.csv"
FIELDS = {
    "cplx": "product complexity",
    "rely": "required reliability",
    "pmat": "process maturity",
    "data": "database size rating",
}
RATINGS = {"vl": "very low", "l": "low", "n": "nominal", "h": "high",
           "vh": "very high", "xh": "extra high"}


def project_types(table, node, conditions=()):
    if not node.kids:
        yield " / ".join(conditions) or "All projects", node
        return
    field = table.names[node.at]
    rating = RATINGS.get(node.v, node.v)
    label = FIELDS.get(field, field)
    for child, match in zip(node.kids, ("is", "differs from")):
        yield from project_types(table, child, (*conditions, f"{label} {match} {rating}"))


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    project_id, size, effort, defects = (
        table.names.index(name) for name in ("idX", "Kloc+", "Effort-", "Defects-")
    )
    complete = [row for row in table.rows if all(row[col.at] != "?" for col in table.y)]
    history = ezr.clone(table, complete)

    print(f"Which of the {len(table.rows)} past projects delivered the best trade-offs?")
    if not complete:
        print("No projects have all three delivery outcomes recorded.")
        return
    if len(complete) < len(table.rows):
        print(f"{len(complete)} projects have all three outcomes recorded and can be ranked.")
    print("Top five by closeness to the ideal of more code, less effort and fewer defects.")
    print("Each outcome has equal weight after scaling against the historical results.")
    print(f"{'Project ID':>10} {'1,000 lines':>12} {'Staff-months':>14} {'Defects':>10}")
    for row in sorted(complete, key=lambda row: ezr.ydist(history, row))[:5]:
        print(f"{row[project_id]:>10} {row[size]:>12,g} {row[effort]:>14,g} {row[defects]:>10,g}")

    print("\nWhat project types can we budget for differently?")
    print("The groups use project ratings to find similar historical delivery trade-offs.")
    print("Use the median effort as a starting point and the upper quartile as a higher")
    print("planning reference. Both are based on past projects in the group.")
    previous_leaf = ezr.the.Leaf
    try:
        ezr.the.Leaf = 15
        tree = ezr.tree(history, complete)
    finally:
        ezr.the.Leaf = previous_leaf

    groups = [(name, node, []) for name, node in project_types(history, tree)]
    by_leaf = {id(node): rows for _, node, rows in groups}
    for row in table.rows:
        by_leaf[id(ezr.leaf(tree, row))].append(row)

    for number, (name, _, rows) in enumerate(groups, start=1):
        sizes, efforts, bug_counts = [
            [row[index] for row in rows if row[index] != "?"]
            for index in (size, effort, defects)
        ]
        upper = quantiles(efforts, method="inclusive")[2] if len(efforts) > 1 else efforts[0]
        print(f"\nType {number} — {name.capitalize()} ({len(rows)} projects)")
        print(f"  Budget reference: {median(efforts):,.1f} staff-months median, "
              f"{upper:,.1f} at the upper quartile.")
        print(f"  Median delivery: {median(sizes):,.1f} thousand lines "
              f"and {median(bug_counts):,g} defects.")


if __name__ == "__main__":
    main()
