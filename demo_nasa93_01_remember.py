"""Summarize historical delivery trade-offs and budget reference groups."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

from demo_marketing_01_remember import load_customers


DATA = Path(__file__).with_name("data") / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
GOALS = (SIZE, EFFORT, DEFECTS)


def show_shortlist(projects, project_ids):
    outcomes = [
        (project_id, tuple(project[field] for field in GOALS))
        for project_id, project in zip(project_ids, projects)
        if all(project[field] is not None for field in GOALS)
    ]
    print(f"1. Which projects delivered the best trade-offs? ({len(projects)} projects)")
    if not outcomes:
        print("No project has all three recorded outcomes.")
        return

    # Orient every goal so that larger is better.
    scores = [(project_id, (size, -effort, -defects))
              for project_id, (size, effort, defects) in outcomes]
    frontier = [
        (project_id, score) for project_id, score in scores
        if not any(other != score and all(b >= a for a, b in zip(score, other))
                   for _, other in scores)
    ]
    bounds = [(min(values), max(values)) for values in zip(*(score for _, score in scores))]

    def distance(entry):
        return sum(((high - value) / (high - low)) ** 2
                   for value, (low, high) in zip(entry[1], bounds) if high > low)

    print(f"Compared {len(outcomes)} projects with complete size, effort and defect records.")
    print(f"{len(frontier)} projects had no peer that matched or beat them on all three")
    print("measures while doing better on at least one.")
    print("These five came closest to the largest delivery, lowest effort and fewest bugs,")
    print("giving each measure equal weight after scaling it to its observed range.")
    print("Project ID   Thousand lines   Staff-months   Recorded bugs")
    for project_id, (size, effort, defects) in sorted(frontier, key=distance)[:5]:
        print(f"{project_id:>10}   {size:>14,.1f}   {-effort:>12,.1f}   {-defects:>13,.0f}")
    print("IDs of all projects on the trade-off frontier")
    print(", ".join(project_id for project_id, _ in frontier))


def show_budget_groups(projects):
    print("\n2. What project types can we budget for differently?")
    sizes = [project[SIZE] for project in projects if project[SIZE] is not None]
    if not sizes:
        print("No project has a recorded size.")
        return
    cutoff = median(sizes)
    groups = defaultdict(list)
    for project in projects:
        if project[SIZE] is not None and project["cplx"] is not None:
            groups[project[SIZE] > cutoff, project["cplx"].strip() in {"vh", "xh"}].append(project)

    print(f"Use estimated size and complexity to choose a reference group. Smaller means")
    print(f"{cutoff:g} thousand lines or less, the historical median. Elevated complexity")
    print("means the recorded rating was very high or extra high.")
    print("Use the median effort as a staffing baseline and the median bug count")
    print("as a reference for test and rework planning.")
    for (large, elevated), group in sorted(groups.items()):
        scope = "Larger" if large else "Smaller"
        complexity = "elevated" if elevated else "standard"
        medians = []
        for field in GOALS:
            values = [project[field] for project in group if project[field] is not None]
            medians.append(f"{median(values):,.1f}" if values else "unavailable")
        size, effort, defects = medians
        print(f"  {scope}, {complexity} complexity ({len(group)} projects)")
        print(f"    Medians of {size} thousand lines, {effort} staff-months, {defects} bugs")
    missing = len(projects) - sum(map(len, groups.values()))
    if missing:
        print(f"{missing} projects lacked a size or complexity rating and could not be grouped.")


def main():
    projects = load_customers(DATA)
    # Keep the ignored ID column only as a display label.
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        project_ids = [row["idX"] for row in csv.DictReader(source)]
    show_shortlist(projects, project_ids)
    show_budget_groups(projects)


if __name__ == "__main__":
    main()
