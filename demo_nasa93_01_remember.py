"""Summarize the NASA93 project trade-offs and historical budget groups."""

from pathlib import Path
from statistics import median

import ezr


DRIVERS = {
    "cplx": "Software complexity",
    "rely": "Required reliability",
    "pcap": "Programmer capability",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high",
}


def dominates(table, left, right):
    gains = [(left[col.at] - right[col.at]) * (2 * col.goal - 1)
             for col in table.y]
    return min(gains) >= 0 and max(gains) > 0


def groups(table, node, conditions=()):
    if not node.kids:
        yield node, conditions
        return
    col = table.cols[node.at]
    name = DRIVERS.get(col.txt, col.txt)
    if isinstance(col, ezr.Sym):
        value = RATINGS.get(node.v, node.v)
        tests = (f"{name} is {value}", f"{name} is outside the {value} rating")
    else:
        tests = (f"{name} is at most {node.v}", f"{name} is above {node.v}")
    for child, test in zip(node.kids, tests):
        yield from groups(table, child, (*conditions, test))


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    project, size, effort, defects = (
        table.names.index(name)
        for name in ("idX", "Kloc+", "Effort-", "Defects-")
    )
    complete = [row for row in table.rows
                if all(row[col.at] != "?" for col in table.y)]
    outcomes = ezr.clone(table, complete)
    frontier = [
        row for row in complete
        if not any(dominates(outcomes, other, row) for other in complete)
    ]
    ranked = sorted(frontier, key=lambda row: ezr.ydist(outcomes, row))

    print(f"NASA93 | {len(table.rows)} historical software projects")
    print("\n1. Which projects best balanced size, effort, and defects?")
    if len(complete) < len(table.rows):
        print(f"Projects with all three outcomes recorded: {len(complete)}")
    print("Five closest to the ideal of more code, fewer staff-months, and fewer defects.")
    print("Each goal gets equal weight after scaling against the historical data.")
    print(f"{'Project':>7} {'1,000 lines':>12} {'Staff-months':>14} {'Defects':>10}")
    for row in ranked[:5]:
        print(f"{row[project]:>7} {row[size]:>12,g} {row[effort]:>14,g}"
              f" {row[defects]:>10,g}")
    print(f"\n{len(frontier)} projects are on the trade-off frontier. For each, no other")
    print("project matched or beat it on all three goals and improved at least one.")
    print("Frontier project IDs")
    ids = sorted(row[project] for row in frontier)
    for start in range(0, len(ids), 16):
        print("  " + ", ".join(str(value) for value in ids[start:start + 16]))

    print("\n2. What types can we use for budgeting?")
    print("The rules use project ratings. Each group shows historical medians")
    print("and the observed staff-month range for early budget comparisons.")
    minimum = ezr.the.Leaf
    ezr.the.Leaf = 17  # Keep groups large enough for a useful historical comparison.
    try:
        tree = ezr.tree(outcomes, complete)
    finally:
        ezr.the.Leaf = minimum
    for node, conditions in groups(table, tree):
        rows = [row for row in table.rows if ezr.leaf(tree, row) is node]
        rule = " and ".join(conditions).capitalize() or "All projects"
        print(f"\n{rule} ({len(rows)} projects)")
        sizes, efforts, bugs = (
            [row[at] for row in rows if row[at] != "?"]
            for at in (size, effort, defects)
        )
        print(f"  Typical delivery: {median(sizes):,.1f} thousand lines, "
              f"{median(efforts):,.1f} staff-months, {median(bugs):,.1f} defects")
        print(f"  Observed effort: {min(efforts):,g}–{max(efforts):,g} staff-months")


if __name__ == "__main__":
    main()
