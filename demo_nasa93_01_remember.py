"""Summarize NASA93 project trade-offs and budget reference groups."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path
from statistics import median

from demo_marketing_01_remember import read_moot


DATA = Path(__file__).parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
GOALS = (SIZE, EFFORT, DEFECTS)
HIGH_COMPLEXITY = {"h", "vh", "xh"}
OTHER_COMPLEXITY = {"vl", "l", "n"}


def print_shortlist(projects):
    print("Which past projects delivered the most software with the least effort and fewest bugs?")
    eligible = [row for row in projects if all(row[key] is not None for key in GOALS)]
    if not eligible:
        print("No projects have all three outcomes on record.")
        return

    outcomes = {
        row["record"]: (row[SIZE], -row[EFFORT], -row[DEFECTS]) for row in eligible
    }
    reference = [sorted(values) for values in zip(*outcomes.values())]

    def score(row):
        values = outcomes[row["record"]]
        percentiles = [
            (bisect_left(history, value) + bisect_right(history, value)) / (2 * len(history))
            for history, value in zip(reference, values)
        ]
        return sum((1 - percentile) ** 2 for percentile in percentiles)

    frontier = []
    for row in eligible:
        values = outcomes[row["record"]]
        if not any(
            other != values and all(a >= b for a, b in zip(other, values))
            for other in outcomes.values()
        ):
            frontier.append(row)

    ranked = sorted(frontier, key=score)
    print(f"{len(frontier)} of {len(eligible)} projects with complete outcomes sit on the trade-off frontier.")
    print("Beating one of these projects on any outcome requires giving up ground on another.")
    print("The shortlist favors projects closest to the best percentile on all three outcomes, equally weighted.")
    print("KLOC means thousands of lines of code. Record is the data-row number after the header.")
    print(f"{'Record':>6}  {'KLOC':>8}  {'Staff-months':>12}  {'Defects':>9}")
    for row in ranked[:8]:
        print(f"{row['record']:>6}  {row[SIZE]:>8,.1f}  "
              f"{row[EFFORT]:>12,.1f}  {row[DEFECTS]:>9,.0f}")
    print("All frontier records:", ", ".join(str(row["record"]) for row in frontier))
    if len(eligible) < len(projects):
        print(f"{len(projects) - len(eligible)} projects lack one or more outcomes.")


def print_budget_groups(projects):
    print("\nWhat project types should we budget for?")
    sizes = [row[SIZE] for row in projects if row[SIZE] is not None]
    if not sizes:
        print("No recorded sizes are available to form budget groups.")
        return

    cutoff = median(sizes)
    print(f"Use estimated size and rated complexity to pick a reference group. "
          f"Smaller means {cutoff:g} KLOC or less, the historical median.")
    print("Higher complexity covers high through extra high. Lower covers nominal and below.")
    print("Use median effort as a starting point and the observed range to gauge reserve. "
          "Historical defect counts help scope testing and rework.")

    groups = defaultdict(list)
    for row in projects:
        complexity = (row["cplx"] or "").strip()
        if row[SIZE] is not None and complexity in HIGH_COMPLEXITY | OTHER_COMPLEXITY:
            groups[row[SIZE] > cutoff, complexity in HIGH_COMPLEXITY].append(row)

    def typical(group, key, decimals):
        values = [row[key] for row in group if row[key] is not None]
        if not values:
            return "unavailable"
        return f"{median(values):,.1f} ({min(values):,.{decimals}f}–{max(values):,.{decimals}f}, n={len(values)})"

    print(f"{'Project type':28} {'Projects':>8}  {'Staff-months':29}  Defects")
    print("                                     Medians (observed range, number measured)")
    for (larger, higher), group in sorted(groups.items()):
        size = "Larger" if larger else "Smaller"
        complexity = "higher" if higher else "lower"
        name = f"{size}, {complexity} complexity"
        print(f"{name:28} {len(group):>8}  {typical(group, EFFORT, 1):29}  "
              f"{typical(group, DEFECTS, 0)}")
        print("  Records:", ", ".join(str(row["record"]) for row in group))

    unassigned = len(projects) - sum(map(len, groups.values()))
    if unassigned:
        print(f"{unassigned} projects lack a usable size or complexity rating.")


if __name__ == "__main__":
    projects = [
        dict(row, record=record) for record, row in enumerate(read_moot(DATA), start=1)
    ]
    print_shortlist(projects)
    print_budget_groups(projects)
