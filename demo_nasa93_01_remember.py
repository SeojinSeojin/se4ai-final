"""Report NASA project trade-offs and historical budgeting groups."""

from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).with_name("data") / "nasa93dem.csv"
MIN_GROUP = 16
DRIVERS = {
    "cplx": "product complexity",
    "rely": "required reliability",
    "data": "database size rating",
}
RATINGS = {"vl": "very low", "l": "low", "n": "nominal",
           "h": "high", "vh": "very high", "xh": "extra high"}


def project_types(table, node, rules=()):
    if not node.kids:
        yield ", ".join(rules) or "All projects", node
        return
    name = table.names[node.at]
    driver = DRIVERS.get(name, name)
    rating = RATINGS.get(node.v, node.v)
    yield from project_types(table, node.kids[0], (*rules, f"{driver} rated {rating}"))
    yield from project_types(table, node.kids[1],
                             (*rules, f"{driver} rated anything other than {rating}"))


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    project_id = table.names.index("idX")
    complete = [row for row in table.rows if all(row[c.at] != "?" for c in table.y)]
    reference = ezr.clone(table, complete)
    ranked = sorted(complete, key=lambda row: ezr.ydist(reference, row))

    print("Which past projects best balanced software delivered, effort and bugs?")
    print(f"Top five of {len(complete)} projects with all three outcomes recorded.")
    print("The ranking gives equal weight after scaling to more code, fewer staff-months")
    print("and fewer recorded defects.")
    print(f"{'Project ID':>10}  {'1,000 lines of code':>19}  {'Staff-months':>12}  {'Defects':>10}")
    for row in ranked[:5]:
        size, effort, defects = (row[c.at] for c in table.y)
        print(f"{row[project_id]:>10}  {size:>19,.1f}  {effort:>12,.1f}  {defects:>10,}")

    previous_leaf = ezr.the.Leaf
    ezr.the.Leaf = MIN_GROUP
    try:
        tree = ezr.tree(reference, complete)
    finally:
        ezr.the.Leaf = previous_leaf

    print("\nProject types for budgeting")
    print("Use the project ratings to find the closest historical group. The tree uses")
    print("past outcomes to choose the splits. Each group had at least 16 complete records.")
    print("Use median effort as a starting point for staffing and the defect count as")
    print("context for test planning. The table shows historical medians.")
    groups = {id(node): [] for node in ezr.leafs(tree)}
    for row in table.rows:
        groups[id(ezr.leaf(tree, row))].append(row)
    for label, node in project_types(table, tree):
        members = groups[id(node)]
        size, effort, defects = (
            median(row[c.at] for row in members if row[c.at] != "?") for c in table.y
        )
        print(f"  {label.capitalize()} ({len(members)} projects)")
        print(f"    {size:,.1f} thousand lines of code, {effort:,.1f} staff-months, "
              f"{defects:,.1f} defects")


if __name__ == "__main__":
    main()
