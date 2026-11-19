"""Report historical software delivery trade-offs and effort benchmarks."""

from statistics import median

import ezr
from demo_marketing_01_remember import segments


RATINGS = {"h": "high", "n": "nominal"}
FACTORS = {
    "cplx": "product complexity",
    "rely": "required reliability",
    "apex": "applications experience",
    "data": "database size",
}
TYPE_NAMES = {
    ("apex", True): "High-complexity work with high applications experience",
    ("apex", False): "High-complexity work with other experience ratings",
    ("rely", False): "High-complexity work with non-nominal reliability",
    ("data", True): "Other complexity ratings with nominal database size",
    ("data", False): "Other complexity ratings with non-nominal database size",
}


def main():
    projects = ezr.Tbl(ezr.csv("data/nasa93dem.csv"))
    project_id, size, effort, bugs = (
        projects.names.index(name) for name in ("idX", "Kloc+", "Effort-", "Defects-")
    )
    complete = [
        row for row in projects.rows if all(row[col.at] != "?" for col in projects.y)
    ]

    def outcomes(row):
        return row[size], -row[effort], -row[bugs]

    def dominates(other, row):
        pairs = list(zip(outcomes(other), outcomes(row)))
        return all(a >= b for a, b in pairs) and any(a > b for a, b in pairs)

    leaders = [row for row in complete if not any(dominates(other, row) for other in complete)]
    leaders.sort(key=lambda row: (ezr.ydist(projects, row), row[project_id]))
    print("Which projects delivered the most software for the least effort and fewest defects?")
    print(f"Project {leaders[0][project_id]} offers the best overall balance.")
    print(f"{len(leaders)} of {len(complete)} projects represent the best available trade-offs.")
    print("For each one, no other project matched or beat it on all three measures "
          "and improved on at least one.")
    print("The list starts with the closest overall balance, giving equal weight "
          "to the three measures after scaling each to a common range.")
    print(f"{'Project ID':>10}  {'1,000 lines':>11}  {'Staff-months':>12}  {'Defects':>9}")
    for row in leaders:
        print(f"{row[project_id]:>10}  {row[size]:>11,g}  {row[effort]:>12,g}  {row[bugs]:>9,g}")

    previous_leaf_size = ezr.the.Leaf
    try:
        ezr.the.Leaf = 14
        tree = ezr.tree(projects, complete)
    finally:
        ezr.the.Leaf = previous_leaf_size

    print("\nProject types for budget planning")
    print("Match a new project to the ratings shown below. Use the historical median "
          "effort as a starting budget and the observed range to see how much effort varied.")
    print("The groups use project ratings as rules, chosen to group projects with similar "
          "overall delivery outcomes. Each group contains at least 14 projects.")
    if len(complete) != len(projects.rows):
        print(f"{len(projects.rows) - len(complete)} projects with missing outcomes were omitted.")

    for number, (group, rules) in enumerate(
        sorted(segments(tree), key=lambda pair: median(row[effort] for row in pair[0].rows)),
        start=1,
    ):
        matches = [(projects.names[at], side == "at most", value) for at, side, value in rules]
        name = TYPE_NAMES.get(matches[-1][:2], f"Project type {number}") if matches else "All projects"
        print(f"\n{name} ({len(group.rows)} projects)")
        if matches:
            criteria = [f"{FACTORS.get(field, field)} {'rated' if same else 'rated other than'} "
                        f"{RATINGS.get(value, value)}" for field, same, value in matches]
            print("  Match " + ", ".join(criteria) + ".")
        efforts = [row[effort] for row in group.rows]
        print(f"  Median effort {median(efforts):,g} staff-months "
              f"(observed {min(efforts):,g} to {max(efforts):,g}).")
        print(f"  Median delivery {median(row[size] for row in group.rows):,g} thousand lines "
              f"and {median(row[bugs] for row in group.rows):,g} defects.")


if __name__ == "__main__":
    main()
