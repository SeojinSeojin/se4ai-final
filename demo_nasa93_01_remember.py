"""Shortlist historical NASA projects and profile four budgeting groups."""

from statistics import median, quantiles

import ezr


DRIVERS = {"cplx": "product complexity", "rely": "required reliability",
           "data": "database size rating"}
RATINGS = {"h": "high", "n": "nominal"}
TYPES = ("High complexity / nominal reliability",
         "High complexity / other reliability ratings",
         "Other complexity ratings / nominal database size",
         "Other complexity ratings / other database sizes")


def project_types(table, node, rules=()):
    if not node.kids:
        yield rules, node.rows
        return
    driver = DRIVERS[table.names[node.at]]
    rating = RATINGS[node.v]
    for child, verb in zip(node.kids, ("is", "differs from")):
        yield from project_types(table, child, (*rules, f"{driver} {verb} {rating}"))


def main():
    table = ezr.Tbl(ezr.csv("data/nasa93dem.csv"))
    project_id = table.names.index("idX")
    size, effort, defects = (table.names.index(name)
                             for name in ("Kloc+", "Effort-", "Defects-"))
    complete = [row for row in table.rows if all(row[c.at] != "?" for c in table.y)]

    print(f"1. Best overall trade-offs among {len(table.rows)} past projects")
    print("The shortlist gives equal weight to delivering more code, using fewer "
          "staff-months, and recording fewer defects after putting the three measures "
          "on a common scale.")
    if len(complete) != len(table.rows):
        print(f"Excluded {len(table.rows) - len(complete)} projects with missing outcomes.")
    print(f"{'Project ID':>10}  {'1,000 lines':>12}  {'Staff-months':>13}  {'Defects':>9}")
    for row in sorted(complete, key=lambda row: ezr.ydist(table, row))[:5]:
        print(f"{row[project_id]:>10}  {row[size]:>12,.1f}  "
              f"{row[effort]:>13,.1f}  {row[defects]:>9,}")

    print("\n2. Four project types for budgeting")
    print("Use the rating rules to find comparable projects. Start with the group's "
          "median effort and use its middle 50% to see how widely effort varied.")
    # A minimum of 16 projects per leaf gives four groups on this dataset.
    previous_leaf = ezr.the.Leaf
    try:
        ezr.the.Leaf = 16
        tree = ezr.tree(table, complete)
    finally:
        ezr.the.Leaf = previous_leaf

    for name, (rules, rows) in zip(TYPES, project_types(table, tree), strict=True):
        sizes, efforts, bugs = ([row[i] for row in rows] for i in (size, effort, defects))
        lower, _, upper = quantiles(efforts, method="inclusive")
        print(f"\n{name} ({len(rows)} projects)")
        print(f"  Use when {' and '.join(rules)}.")
        print(f"  Median effort {median(efforts):,.1f} staff-months "
              f"(middle 50% {lower:,.1f}–{upper:,.1f}).")
        print(f"  Median delivery {median(sizes):,.1f} thousand lines "
              f"and {median(bugs):,.0f} recorded defects.")


if __name__ == "__main__":
    main()
