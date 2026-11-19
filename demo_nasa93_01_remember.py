"""Find historical project benchmarks and budgeting groups in NASA93."""

from pathlib import Path
from statistics import median, quantiles

import ezr


def show_project(row, project_id, goals):
    size, effort, defects = (row[col.at] for col in goals)
    print(f"  Project {row[project_id]} — {size:,g} thousand lines of code, "
          f"{effort:,g} staff-months, {defects:,g} recorded defects")


def budget_groups(table, node, rules=()):
    if not node.kids:
        yield node.rows, rules
        return

    feature = {"cplx": "Complexity", "rely": "Required reliability"}[table.names[node.at]]
    rating = {"l": "low", "n": "nominal", "h": "high", "vh": "very high",
              "xh": "extra high"}[node.v]
    for child, relation in zip(node.kids, ("rated", "rated something other than")):
        yield from budget_groups(table, child, (*rules, f"{feature} {relation} {rating}"))


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    project_id = table.names.index("idX")
    goals = table.y
    rows = [row for row in table.rows if all(row[col.at] != "?" for col in goals)]
    ranked = sorted(rows, key=lambda row: ezr.ydist(table, row))

    print("Which past projects best balanced output, effort and defects?")
    print(f"Top five of {len(rows)} projects with all three outcomes recorded. "
          "The ranking gives equal weight to more code, fewer staff-months and "
          "fewer defects after putting the three measures on comparable scales.")
    for row in ranked[:5]:
        show_project(row, project_id, goals)

    for goal, label in zip(goals, ("Most code", "Least effort", "Fewest defects")):
        best = (max if goal.goal else min)(row[goal.at] for row in rows)
        print(label)
        for row in rows:
            if row[goal.at] == best:
                show_project(row, project_id, goals)

    print("\nProject types and historical budget benchmarks")
    print("Match new projects using their ratings. Start with the median effort for "
          "that type and use the 75th percentile as a higher-effort planning case.")
    if len(rows) < len(table.rows):
        print(f"Budget benchmarks also use the {len(rows)} complete records "
              f"out of {len(table.rows)} projects.")
    ezr.the.Leaf = 18
    tree = ezr.tree(table, rows)
    for projects, rules in budget_groups(table, tree):
        size, effort, defects = ([row[col.at] for row in projects] for col in goals)
        _, typical, upper = quantiles(effort, method="inclusive")
        print(f"  {' / '.join(rules)} ({len(projects)} projects)")
        print(f"    Median effort {typical:,.1f} staff-months | "
              f"75th percentile {upper:,.1f} staff-months")
        print(f"    Median output {median(size):,.1f} thousand lines of code | "
              f"Median recorded defects {median(defects):,.1f}")


if __name__ == "__main__":
    main()
