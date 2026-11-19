"""Explain a NASA93 effort estimate and show the evidence for a budget decision."""

import csv
import math
from pathlib import Path
from statistics import median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
CASE_ID = "43"
NEIGHBOR_COUNT = 5


def read_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source, skipinitialspace=True)
        ratings = [
            name for name in reader.fieldnames
            if name[0].islower() and not name.endswith(("+", "-", "X"))
        ]
        projects = []
        for row in reader:
            project = {}
            for name, raw in row.items():
                value = raw.strip()
                project[name] = (
                    None if value == "?" else
                    float(value) if name[0].isupper() else value
                )
            projects.append(project)
    return projects, ratings


def closest(proposal, history, ratings, size_span):
    def distance(project):
        size_gap = abs(math.log(proposal[SIZE] / project[SIZE])) / size_span
        pairs = [(proposal[name], project[name]) for name in ratings]
        known = [(left, right) for left, right in pairs if left is not None and right is not None]
        rating_gap = sum(left != right for left, right in known) / len(known) if known else 0
        return (size_gap + rating_gap) / 2 if known else size_gap

    return sorted(history, key=distance)[:NEIGHBOR_COUNT]


def main():
    projects, ratings = read_projects()
    example = next(project for project in projects if project["idX"] == CASE_ID)
    proposal = {name: example[name] for name in [SIZE, *ratings]}
    history = [
        project for project in projects
        if project["idX"] != CASE_ID
        and project[SIZE] is not None and project[SIZE] > 0
        and project[EFFORT] is not None and project[DEFECTS] is not None
    ]
    # Constant historical ratings cannot distinguish one precedent from another.
    ratings = [
        name for name in ratings
        if len({project[name] for project in history if project[name] is not None}) > 1
    ]
    sizes = [project[SIZE] for project in history]
    size_span = math.log(max(sizes) / min(sizes)) or 1
    peers = closest(proposal, history, ratings, size_span)
    effort = median(project[EFFORT] for project in peers)
    defects = median(project[DEFECTS] for project in peers)
    typical_size = median(sizes)
    typical_effort = median(project[EFFORT] for project in history)

    effort_limit, defect_limit = (
        quantiles([project[outcome] for project in history], n=4, method="inclusive")[2]
        for outcome in (EFFORT, DEFECTS)
    )
    reject = effort > effort_limit and defects > defect_limit

    # Re-estimate at a typical scope while holding every other input fixed.
    smaller = dict(proposal)
    smaller[SIZE] = typical_size
    smaller_peers = closest(smaller, history, ratings, size_span)
    smaller_effort = median(project[EFFORT] for project in smaller_peers)

    print("NASA93 budget review — example proposal")
    print(f"Estimated scope is {proposal[SIZE]:,.1f} thousand lines of code.")
    print(f"The example uses project {CASE_ID}'s profile. Its results are held out.")
    print()
    print("1. Why the effort estimate is high")
    print(f"We estimate {effort:,.1f} staff-months and {defects:,.0f} defects,")
    print(f"using the middle observed result for each measure among the five closest projects.")
    print(f"The typical project in this history was {typical_size:,.1f} thousand lines")
    print(f"and took {typical_effort:,.1f} staff-months.")
    print(f"This proposal is about {proposal[SIZE] / typical_size:.1f} times that size.")
    print(f"At typical size with the same ratings, the estimate is {smaller_effort:,.1f}")
    print("staff-months. This comparison shows how estimated scope changes which")
    print("past projects inform the estimate.")
    print()
    print("2. Recommendation and the closest past projects")
    print("Reject as submitted." if reject else "The example rule does not call for rejection.")
    print(f"The example rule calls for rejection when both estimates exceed the")
    print(f"historical upper-quartile cutoffs of {effort_limit:,.1f} staff-months")
    print(f"and {defect_limit:,.0f} defects.")
    print("We give equal weight to relative code size and the share of known")
    print("project ratings that differ. Effort and defects play no part in the match.")
    print()
    print(f"{'Project ID':>10} {'Thousand lines':>15} {'Ratings equal':>14} "
          f"{'Staff-months':>14} {'Defects':>10}")
    for project in peers:
        known = [name for name in ratings if proposal[name] is not None and project[name] is not None]
        matches = sum(proposal[name] == project[name] for name in known)
        rating_count = f"{matches}/{len(known)}" if known else "unknown"
        print(f"{project['idX']:>10} {project[SIZE]:>15,.1f} {rating_count:>14} "
              f"{project[EFFORT]:>14,.1f} {project[DEFECTS]:>10,.0f}")
    print()
    print(f"Actual effort among these projects ranged from {min(p[EFFORT] for p in peers):,.1f}")
    print(f"to {max(p[EFFORT] for p in peers):,.1f} staff-months.")


if __name__ == "__main__":
    main()
