"""Explain a worked NASA93 budget decision using comparable projects."""

import csv
import math
from pathlib import Path
from statistics import median, mode


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
NEIGHBORS = 5
BUDGET = 300
DEFECT_LIMIT = 2_000

PROPOSAL_CHANGES = {
    SIZE: 233.0,
    "rely": "vh",
    "cplx": "vh",
    "time": "xh",
    "stor": "xh",
}
EXPLANATIONS = {
    SIZE: "The proposed codebase is larger than a typical project in the archive",
    "rely": "The proposal calls for very high reliability",
    "cplx": "The software is rated very complex",
    "time": "The software has exceptionally tight runtime constraints",
    "stor": "The software has exceptionally tight memory constraints",
}


def read_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source, skipinitialspace=True)
        ratings = [name for name in reader.fieldnames
                   if not name[0].isupper() and not name.endswith(("+", "-", "X"))]
        projects = []
        for raw in reader:
            project = {}
            for name, cell in raw.items():
                value = cell.strip()
                if value in ("", "?"):
                    project[name] = None
                elif name[0].isupper() and not name.endswith("X"):
                    project[name] = float(value)
                else:
                    project[name] = value
            if project[SIZE] and all(project[key] is not None for key in (EFFORT, DEFECTS)):
                projects.append(project)
    return ratings, projects


def distance(proposal, project, ratings):
    size_gap = abs(math.log2(project[SIZE] / proposal[SIZE]))
    # An unknown historical rating provides no evidence of a match.
    rating_gap = sum(proposal[key] != project[key] for key in ratings) / len(ratings)
    return size_gap + 2 * rating_gap


def closest(proposal, projects, ratings):
    return sorted(projects, key=lambda project: distance(proposal, project, ratings))[:NEIGHBORS]


def main():
    ratings, projects = read_projects()
    typical = {key: mode(project[key] for project in projects if project[key] is not None)
               for key in ratings}
    typical[SIZE] = median(project[SIZE] for project in projects)
    proposal = {**typical, **PROPOSAL_CHANGES}
    matches = closest(proposal, projects, ratings)
    effort = median(project[EFFORT] for project in matches)
    defects = median(project[DEFECTS] for project in matches)

    print("NASA93 budget review | illustrative software proposal")
    print(f"Proposed scope: {proposal[SIZE]:g} thousand lines of code. "
          "Unspecified ratings use the most common historical rating.")
    print(f"Assumed approval limits: {BUDGET:,} staff-months and {DEFECT_LIMIT:,} recorded defects.")
    print()
    print("1. Why is the effort estimate high?")
    print(f"The five closest past projects put the estimate at {effort:,.0f} staff-months "
          f"(their median), against a budget of {BUDGET:,}.")

    effects = []
    for key in PROPOSAL_CHANGES:
        changed = {**proposal, key: typical[key]}
        comparison = median(project[EFFORT] for project in closest(changed, projects, ratings))
        effects.append((effort - comparison, key, comparison))
    for reduction, key, comparison in sorted(effects, reverse=True):
        if reduction <= 0:
            continue
        typical_value = (f"{typical[SIZE]:g} thousand lines" if key == SIZE
                         else "the most common historical rating")
        print(f"- {EXPLANATIONS[key]}. Using {typical_value} for that one input "
              f"brings the matched estimate to {comparison:,.0f} staff-months.")
    print("Each comparison uses a fresh set of matches. The differences describe what "
          "the estimate responds to and should not be added together.")

    print()
    print("2. Should Morgan approve the proposal as submitted?")
    effort_over = sum(project[EFFORT] > BUDGET for project in matches)
    defects_over = sum(project[DEFECTS] > DEFECT_LIMIT for project in matches)
    reject = effort_over > NEIGHBORS // 2 or defects_over > NEIGHBORS // 2
    print("Recommendation: " + ("Reject as submitted." if reject else "Approve under these limits."))
    print(f"{effort_over} of {NEIGHBORS} matches exceeded the effort limit and "
          f"{defects_over} of {NEIGHBORS} exceeded the defect limit. "
          f"The median recorded defect count was {defects:,.0f}.")
    print("The example rejects when a majority exceeds either limit.")
    print()
    print("Closest completed projects, in order of similarity")
    print(f"{'Project ID':>10} {'Size (KLOC)':>12} {'Staff-months':>14} {'Defects':>10}")
    for project in matches:
        print(f"{project['idX']:>10} {project[SIZE]:>12,g} {project[EFFORT]:>14,g} "
              f"{project[DEFECTS]:>10,g}")
    print()
    print("Matches use code size and project ratings. A twofold size difference "
          "counts as much as disagreeing on half the ratings. Historical effort "
          "and defects are used only after matching.")


if __name__ == "__main__":
    main()
