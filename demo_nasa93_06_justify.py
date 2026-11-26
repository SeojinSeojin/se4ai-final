"""Use NASA93 project histories to explain an estimate and a budget decision."""

import csv
import math
from pathlib import Path
from statistics import median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
EFFORT = "Effort-"
DEFECTS = "Defects-"
EXAMPLE_ID = "44"
NEIGHBORS = 5


def read_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        # MOOT reserves goals and ignored columns. Planned size is handled
        # separately because the decision is for a specified scope.
        predictors = [
            name for name in reader.fieldnames
            if not name.endswith(("+", "-", "X"))
        ]
        projects = []
        for row in reader:
            project = {}
            for name, value in row.items():
                value = value.strip()
                if value == "?":
                    project[name] = None
                else:
                    project[name] = float(value) if name[0].isupper() else value
            projects.append(project)
    return projects, predictors


def closest(proposal, history, predictors, spans):
    def distance(project):
        differences = []
        for name in predictors:
            left, right = proposal[name], project[name]
            if left is None or right is None:
                continue
            if name in spans:
                span = spans[name]
                differences.append(min(abs(left - right) / span, 1) if span else 0)
            else:
                differences.append(float(left != right))
        size_gap = abs(math.log(proposal[SIZE] / project[SIZE])) / spans[SIZE]
        # Give scope and the full set of project ratings equal weight.
        profile_gap = sum(differences) / len(differences) if differences else 1
        return (min(size_gap, 1) + profile_gap) / 2

    return sorted(history, key=distance)[:NEIGHBORS]


def main():
    projects, predictors = read_projects()
    example = next(project for project in projects if project["idX"] == EXAMPLE_ID)
    proposal = {name: example[name] for name in [SIZE, *predictors]}
    history = [
        project for project in projects
        if project["idX"] != EXAMPLE_ID
        and all(project[name] is not None for name in (SIZE, EFFORT, DEFECTS))
    ]
    sizes = [project[SIZE] for project in history]
    spans = {SIZE: math.log(max(sizes) / min(sizes))}
    for name in predictors:
        if name[0].isupper():
            values = [project[name] for project in history if project[name] is not None]
            spans[name] = max(values) - min(values) if values else 0

    peers = closest(proposal, history, predictors, spans)
    effort = median(project[EFFORT] for project in peers)
    defects = median(project[DEFECTS] for project in peers)
    effort_limit = quantiles(project[EFFORT] for project in history)[2]
    defect_limit = quantiles(project[DEFECTS] for project in history)[2]
    both_high = sum(
        project[EFFORT] > effort_limit and project[DEFECTS] > defect_limit
        for project in peers
    )
    typical_size = median(sizes)
    smaller_peers = closest({**proposal, SIZE: typical_size}, history, predictors, spans)
    smaller_effort = median(project[EFFORT] for project in smaller_peers)

    print("NASA93 budget review")
    print(
        f"Illustrative proposal based on project {EXAMPLE_ID}. Its recorded size is used "
        "as planned scope, and its outcomes are held out."
    )
    print(f"The comparison uses {len(history)} other projects.")
    print()
    print("Why the effort estimate is high")
    print(
        f"The proposal calls for {proposal[SIZE]:,.1f} thousand lines of code. "
        f"The typical past project had {typical_size:,.1f} thousand."
    )
    print(
        f"The middle effort among the five closest projects was {effort:,.0f} "
        f"staff-months, compared with {median(p[EFFORT] for p in history):,.0f} "
        "staff-months across the full comparison set."
    )
    print(
        f"At the typical size, keeping the proposal's ratings fixed, the same "
        f"method estimates {smaller_effort:,.0f} staff-months. This comparison "
        "shows how much planned scope matters to this estimate."
    )
    print()
    print("Budget recommendation")
    print(
        "For this demo, reject as submitted if a majority of the five closest "
        "projects exceeded both historical upper-quartile thresholds."
    )
    print(f"Thresholds are {effort_limit:,.2f} staff-months and {defect_limit:,.2f} defects.")
    decision = "Reject as submitted" if both_high > len(peers) / 2 else "Do not reject under this rule"
    print(f"{decision}. {both_high} of {len(peers)} peers exceeded both thresholds.")
    print(f"The middle defect count among these peers was {defects:,.0f}.")
    print()
    print("Closest past projects, in order of similarity")
    print("Similarity weighs proportional size differences and agreement on project ratings equally.")
    print(" Project   Size (1,000 lines)   Staff-months   Recorded defects   Above both")
    for project in peers:
        above_both = project[EFFORT] > effort_limit and project[DEFECTS] > defect_limit
        print(
            f"{project['idX']:>8} {project[SIZE]:>19,.1f} "
            f"{project[EFFORT]:>14,.1f} {project[DEFECTS]:>18,.0f} "
            f"{'Yes' if above_both else 'No':>12}"
        )


if __name__ == "__main__":
    main()
