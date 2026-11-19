"""Find strong historical trade-offs and budget reference groups for Morgan."""

import csv
from pathlib import Path
from statistics import median

from demo_marketing_03_certify import split

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"


def read_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for raw in csv.DictReader(source):
            project = {"idX": raw["idX"].strip()}
            for name, value in raw.items():
                if name.endswith("X"):
                    continue
                value = value.strip()
                project[name] = (
                    None if value in ("", "?")
                    else float(value) if name[0].isupper()
                    else value
                )
            yield project


def show_best(projects):
    goals = (SIZE, EFFORT, DEFECTS)
    outcomes = [
        ((-p[SIZE], p[EFFORT], p[DEFECTS]), p["idX"])
        for p in projects if all(p[goal] is not None for goal in goals)
    ]
    frontier = [
        (scores, project_id) for scores, project_id in outcomes
        if not any(other != scores and all(a <= b for a, b in zip(other, scores))
                   for other, _ in outcomes)
    ]
    print("Which past projects delivered the most software for the least effort and fewest bugs?")
    if frontier:
        midpoint = median(-scores[0] for scores, _ in outcomes)
        large = [(scores, project_id) for scores, project_id in frontier
                 if -scores[0] >= midpoint]
        print(f"Project {min(frontier)[1]} delivered the most software overall.")
        print(f"Among projects delivering at least {midpoint:g} thousand lines, "
              f"project {min(large, key=lambda item: item[0][1])[1]} used the least effort "
              f"and project {min(large, key=lambda item: item[0][2])[1]} had the fewest defects.")
    print(f"{len(frontier)} of {len(outcomes)} projects with all three outcomes qualify below.")
    print("For each project below, no other project matched or beat it on all three")
    print("measures while doing strictly better on at least one. Largest deliveries appear first.")
    if len(outcomes) < len(projects):
        print(f"{len(projects) - len(outcomes)} projects had missing outcomes.")
    print(f"{'Project ID':>10} {'1,000 lines':>12} {'Staff-months':>14} {'Defects':>10}")
    for (negative_size, effort, defects), project_id in sorted(frontier):
        print(f"{project_id:>10} {-negative_size:>12,g} {effort:>14,g} {defects:>10,g}")


def show_groups(projects):
    sizes = [p[SIZE] for p in projects if p[SIZE] is not None]
    print("\nWhat types of projects can we budget for differently?")
    print("For a new project, use its estimated size and required reliability to pick a group.")
    if sizes:
        cutoff = median(sizes)
        large, small = split(projects, SIZE, cutoff)
        print(f"Large starts at {cutoff:g} thousand lines, the historical median.")
        print("High reliability means a rating of high, very high, or extra high.")
        for label, members in (("Small", small), ("Large", large)):
            known = [p for p in members if p["rely"] is not None]
            for high, requirement in ((False, "lower reliability"), (True, "high reliability")):
                group = [
                    p for p in known if (p["rely"] in ("h", "vh", "xh")) == high
                ]
                if group:
                    efforts = [p[EFFORT] for p in group if p[EFFORT] is not None]
                    if efforts:
                        budget = (
                            f"median {median(efforts):,g} staff-months, "
                            f"range {min(efforts):,g}–{max(efforts):,g} "
                            f"across {len(efforts)} with recorded effort"
                        )
                    else:
                        budget = "effort unavailable"
                    print(f"  {label}, {requirement} ({len(group)} projects) · {budget}")
    unknown = sum(p[SIZE] is None or p["rely"] is None for p in projects)
    if unknown:
        print(f"  Size or reliability unknown ({unknown} projects)")
    print("Use the median as a starting point and the historical range to discuss budget risk.")


def main():
    projects = list(read_projects())
    print(f"NASA software project history ({len(projects)} projects)\n")
    show_best(projects)
    show_groups(projects)


if __name__ == "__main__":
    main()
