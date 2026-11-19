"""Compare historical NASA software outcomes and build budget reference groups."""

import csv
import math
from collections import Counter
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, BUGS = "Kloc+", "Effort-", "Defects-"


def read_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source, skipinitialspace=True)
        goals = [name for name in reader.fieldnames if name.endswith(("+", "-"))]
        drivers = [name for name in reader.fieldnames if not name.endswith(("+", "-", "X"))]
        projects = []
        lines = []
        for row in reader:
            project = {}
            for name, value in row.items():
                value = value.strip()
                project[name] = (
                    None if value == "?" else float(value) if name[0].isupper() else value
                )
            projects.append(project)
            lines.append(reader.line_num)
    id_counts = Counter(p["idX"] for p in projects)
    for project, line in zip(projects, lines):
        project_id = project["idX"]
        if id_counts[project_id] > 1:
            project["idX"] = f"{project_id} (CSV line {line})"
    return projects, goals, drivers


def dominates(left, right, goals):
    differences = [
        (left[name] - right[name]) * (1 if name.endswith("+") else -1)
        for name in goals
    ]
    return min(differences) >= 0 and max(differences) > 0


def report_outcomes(projects, goals):
    complete = [p for p in projects if all(p[name] is not None for name in goals)]
    frontier = [
        p for p in complete if not any(dominates(other, p, goals) for other in complete)
    ]
    print("1. Which projects delivered more software with less effort and fewer bugs?")
    print(f"Compared {len(complete)} of {len(projects)} projects with all three outcomes.")
    if not frontier:
        return
    print(f"{len(frontier)} projects made the shortlist. No other project matched or beat")
    print("a shortlisted project on all three measures while improving at least one.")
    for label, name, choose in (
        ("Most software", SIZE, max),
        ("Least effort", EFFORT, min),
        ("Fewest defects", BUGS, min),
    ):
        best = choose(p[name] for p in frontier)
        ids = ", ".join(p["idX"] for p in frontier if p[name] == best)
        print(f"{label} on the shortlist — project {ids}.")
    print(f"\n{'Project':>7} {'1,000 lines':>12} {'Staff-months':>14} {'Defects':>9}")
    for p in sorted(frontier, key=lambda p: -p[SIZE]):
        print(f"{p['idX']:>7} {p[SIZE]:>12,.2f} {p[EFFORT]:>14,.1f} {p[BUGS]:>9,.0f}")


def distances(projects, drivers):
    numeric = {SIZE: [math.log1p(p[SIZE]) for p in projects if p[SIZE] is not None]}
    for name in drivers:
        if name[0].isupper():
            numeric[name] = [p[name] for p in projects if p[name] is not None]
    spans = {name: max(values) - min(values) for name, values in numeric.items() if values}

    def distance(left, right):
        total = weight = 0.0
        for name in [SIZE, *drivers]:
            a, b = left[name], right[name]
            if a is None or b is None:
                continue
            importance = len(drivers) if name == SIZE else 1
            if name == SIZE:
                a, b = math.log1p(a), math.log1p(b)
            difference = (
                abs(a - b) / (spans[name] or 1) if name in spans else int(a != b)
            )
            total += importance * difference
            weight += importance
        return total / weight if weight else 1.0

    return [
        [distance(left, right) if i != j else 0.0 for j, right in enumerate(projects)]
        for i, left in enumerate(projects)
    ]


def group_projects(projects, drivers, count):
    matrix = distances(projects, drivers)
    candidates = range(len(projects))

    def cost(centers):
        return sum(min(row[i] for i in centers) for row in matrix)

    centers = ()
    for _ in range(count):
        added = min((i for i in candidates if i not in centers),
                    key=lambda i: cost((*centers, i)))
        centers += (added,)

    while True:
        swaps = [
            (*centers[:position], candidate, *centers[position + 1:])
            for position in range(count)
            for candidate in candidates
            if candidate not in centers
        ]
        best = min(swaps, key=cost)
        if cost(best) >= cost(centers) - 1e-9:
            break
        centers = best

    groups = {i: [] for i in centers}
    for i, project in enumerate(projects):
        center = min(centers, key=lambda j: (matrix[i][j], i != j, j))
        groups[center].append(project)
    return [(projects[i], group) for i, group in groups.items()]


def values_for(group, name):
    return [p[name] for p in group if p[name] is not None]


def middle(group, name):
    values = values_for(group, name)
    return median(values) if values else math.inf


def report_groups(projects, drivers):
    groups = sorted(group_projects(projects, drivers, 4),
                    key=lambda item: middle(item[1], SIZE))
    print("\n2. Four project types for setting initial budgets")
    print("Groups use software size and project ratings such as complexity, team")
    print("capability and schedule constraints. Size gets half the weight when all")
    print("inputs are present. Effort and defects are used only to describe each group.")
    print("Use planned size for a new project and compare its ratings with the")
    print("representative project. Historical medians are starting points for review.")
    labels = ("Small", "Mid-size", "Large", "Largest")
    for label, (representative, group) in zip(labels, groups):
        sizes = values_for(group, SIZE)
        effort = values_for(group, EFFORT)
        bugs = values_for(group, BUGS)
        print(f"\n{label} software projects — {len(group)} projects, "
              f"representative project {representative['idX']}")
        if sizes:
            print(f"  Delivered size   {median(sizes):,.1f} thousand lines (median)")
        if effort:
            print(f"  Staff budget     {median(effort):,.1f} staff-months (median), "
                  f"{min(effort):,.1f}–{max(effort):,.1f} observed")
        if bugs:
            print(f"  Quality history  {median(bugs):,.0f} defects (median), "
                  f"{min(bugs):,.0f}–{max(bugs):,.0f} observed")
        print("  Project IDs      " + ", ".join(p["idX"] for p in group))


def main():
    projects, goals, drivers = read_projects()
    report_outcomes(projects, goals)
    report_groups(projects, drivers)


if __name__ == "__main__":
    main()
