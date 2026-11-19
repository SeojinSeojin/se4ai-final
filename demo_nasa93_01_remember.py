"""Identify historical NASA software benchmarks and budget groups."""

from itertools import product
from math import log1p
from pathlib import Path
from statistics import median

from demo_marketing_01_remember import load_moot

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = GOALS = ("Kloc+", "Effort-", "Defects-")


def print_shortlist(projects):
    print("Which projects delivered the most code for the least effort and fewest defects?")
    # Orient all goals so that larger values are better.
    goals = {
        record: tuple(row[key] if key.endswith("+") else -row[key] for key in GOALS)
        for record, row in projects
        if all(key in row for key in GOALS)
    }
    if not goals:
        print("No projects have all three outcomes recorded.")
        return
    leaders = [
        record for record, scores in goals.items()
        if not any(other != scores and all(a >= b for a, b in zip(other, scores))
                   for other in goals.values())
    ]

    # Log scaling keeps large differences from swamping the other goals.
    logged = {
        record: (log1p(size), -log1p(-effort), -log1p(-defects))
        for record, (size, effort, defects) in goals.items()
    }
    ranges = [(min(values), max(values)) for values in zip(*logged.values())]

    def distance(record):
        return sum(
            ((best - value) / (best - worst)) ** 2
            for value, (worst, best) in zip(logged[record], ranges)
            if best > worst
        )

    print(f"{len(leaders)} of {len(goals)} projects with complete outcomes are on the trade-off frontier.")
    print("For each, no other project improved one outcome while matching or improving the other two.")
    print("The five closest to the best observed values are shown first, using equal weight")
    print("for code size, effort and defects after log scaling each to the same range.")
    print(f"{'Project':>7}  {'1,000 lines':>12}  {'Staff-months':>12}  {'Defects':>10}")
    rows = dict(projects)
    for record in sorted(leaders, key=distance)[:5]:
        row = rows[record]
        print(f"{record:>7}  {row[SIZE]:>12,.1f}  {row[EFFORT]:>12,.1f}  {row[DEFECTS]:>10,.0f}")
    print("Project numbers are data-row numbers, starting at 1 below the header.")
    print("All trade-off frontier projects:", ", ".join(map(str, leaders)))


def print_budget_groups(projects):
    print("\nWhat project types should we budget for separately?")
    known = [row for _, row in projects if SIZE in row and "cplx" in row]
    if not known:
        print("No projects have both code size and complexity recorded.")
        return

    cutoff = median(row[SIZE] for row in known)
    high_complexity = {"vh", "xh"}
    print(f"Use {cutoff:g} thousand lines as the historical size split. At or above counts as larger.")
    print("Use the recorded complexity rating. Very high and extra high count as more complex.")
    print("Use expected size and complexity to pick a group, its median effort as a")
    print("staffing benchmark, and its median defect count to inform testing and rework plans.")
    print(f"{'Project type':<29} {'Count':>5}  {'Median staff-months':>19}  {'Median defects':>14}")
    for larger, complex_project in product((False, True), repeat=2):
        group = [
            row for row in known
            if (row[SIZE] >= cutoff) == larger
            and (row["cplx"].strip() in high_complexity) == complex_project
        ]
        name = ("Larger" if larger else "Smaller") + (
            ", more complex" if complex_project else ", lower complexity"
        )
        medians = []
        for key in (EFFORT, DEFECTS):
            values = [row[key] for row in group if key in row]
            medians.append(f"{median(values):,.1f}".removesuffix(".0") if values else "n/a")
        print(f"{name:<29} {len(group):>5}  {medians[0]:>19}  {medians[1]:>14}")
    if len(known) < len(projects):
        print(f"{len(projects) - len(known)} projects are ungrouped due to missing size or complexity.")


def main():
    projects = list(load_moot(DATA))
    print_shortlist(projects)
    print_budget_groups(projects)


if __name__ == "__main__":
    main()
