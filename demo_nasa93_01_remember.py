"""Summarize NASA software delivery and historical budgeting benchmarks."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

from demo_marketing_01_remember import customers, summarize

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
OUTCOMES = (SIZE, EFFORT, DEFECTS)


def show_standouts(records, project_ids):
    outcomes = {
        line: tuple(row[column] if column.endswith("+") else -row[column]
                    for column in OUTCOMES)
        for line, row in records
        if all(row[column] is not None for column in OUTCOMES)
    }
    print("1. Which projects delivered the best balance of size, effort and bugs?")
    print(f"Compared {len(outcomes)} of {len(records)} projects with all three outcomes recorded.")
    if not outcomes:
        return

    # Every outcome is oriented so that higher is better.
    values = list(outcomes.values())
    frontier = [
        line for line, result in outcomes.items()
        if not any(other != result and all(a >= b for a, b in zip(other, result))
                   for other in values)
    ]

    def score(line):
        return sum(
            sum(value > peer for peer in column) + 0.5 * column.count(value)
            for value, column in zip(outcomes[line], zip(*values))
        ) / (len(OUTCOMES) * len(values))

    print(f"{len(frontier)} projects had no peer that matched or beat them on all three")
    print("measures and did strictly better on at least one.")
    print("The shortlist gives equal weight to each project's percentile for code size,")
    print("low staff effort and low bug count. Tied outcomes get the same percentile.")
    ranked = sorted(frontier, key=score, reverse=True)
    print(f"{'Project ID':>10} {'1,000 lines':>12} {'Staff-months':>14} {'Bugs':>10}")
    for line in ranked[:5]:
        size, effort, defects = outcomes[line]
        print(f"{project_ids[line]:>10} {size:12,.1f} {-effort:14,.1f} {-defects:10,.0f}")

    median_size = median(size for size, _, _ in values)
    larger = next(line for line in ranked if outcomes[line][0] >= median_size)
    size, effort, defects = outcomes[larger]
    print(f"Among projects at or above the median code size, the top-ranked was "
          f"project {project_ids[larger]}.")
    print(f"It delivered {size:,.1f} thousand lines in {-effort:,.1f} staff-months "
          f"with {-defects:,.0f} recorded bugs.")


def show_budget_types(rows):
    sizes = [row[SIZE] for row in rows if row[SIZE] is not None]
    cutoff = median(sizes) if sizes else None
    groups = defaultdict(list)
    for row in rows:
        size, complexity = row[SIZE], (row["cplx"] or "").strip()
        if size is None or complexity in ("", "?"):
            groups["Size or complexity unknown"].append(row)
            continue
        scale = "Smaller" if size < cutoff else "Larger"
        complexity_band = "very high or higher" if complexity in ("vh", "xh") else "high or below"
        groups[f"{scale}, complexity {complexity_band}"].append(row)

    print("\n2. Project types and historical budget benchmarks")
    if cutoff is not None:
        print(f"Smaller projects are below {cutoff:g} thousand lines of code, the historical median.")
    print("For a new project, use its expected size and complexity rating to choose a peer group.")
    print("Use the median staff-months as an effort starting point and the bug counts")
    print("as context for planning testing and fixes.")
    print(f"{'Project type':<38} {'Count':>5} {'Median 1,000 lines':>18}"
          f" {'Median staff-months':>19} {'Median bugs':>12}")
    for name, group in sorted(groups.items()):
        size, effort, defects = [
            summarize(group, lambda row: row[column], ",.1f" if column != DEFECTS else ",.0f")
            for column in OUTCOMES
        ]
        print(f"{name:<38} {len(group):5} {size:>18} {effort:>19} {defects:>12}")


def main():
    records = list(customers(DATA))
    # The shared loader drops ignored columns. Read the ID only as a display label.
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        project_ids = {
            line: row["idX"].strip()
            for line, row in enumerate(csv.DictReader(source), start=2)
        }
    show_standouts(records, project_ids)
    show_budget_types([row for _, row in records])


if __name__ == "__main__":
    main()
