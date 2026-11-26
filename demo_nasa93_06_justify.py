"""Explain an effort estimate and show the projects behind a budget decision."""

import csv
import math
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
DEMO_PROJECT = "85"
EFFORT_CAP = 500
DEFECT_CAP = 2_000
PEER_COUNT = 3

DRIVERS = {
    "rely": "required reliability",
    "cplx": "software complexity",
    "time": "execution-time constraints",
    "stor": "storage constraints",
}
RATING_LABELS = {
    "h": "high",
    "vh": "very high",
    "xh": "extra high",
}


def load_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        columns = reader.fieldnames
        projects = []
        for row in reader:
            project = {}
            for column, value in row.items():
                value = value.strip()
                if value == "?":
                    project[column] = None
                elif column[0].isupper():
                    project[column] = float(value)
                else:
                    project[column] = value
            projects.append(project)
    return columns, projects


def distance(proposal, past, ratings, log_size_span):
    """Give log code size and the group of project ratings equal weight."""
    if proposal["Kloc+"] is None or past["Kloc+"] is None:
        size_gap = 1.0
    else:
        size_gap = abs(math.log1p(proposal["Kloc+"]) - math.log1p(past["Kloc+"]))
        size_gap = min(1.0, size_gap / log_size_span) if log_size_span else 0.0
    rating_gap = sum(
        proposal[column] is None or proposal[column] != past[column]
        for column in ratings
    ) / len(ratings)
    return (size_gap + rating_gap) / 2


def main():
    columns, projects = load_projects()
    ratings = [
        name for name in columns
        if name[0].islower() and not name.endswith(("+", "-", "X"))
    ]
    proposal = next(project for project in projects if project["idX"] == DEMO_PROJECT)
    history = [project for project in projects if project["idX"] != DEMO_PROJECT]
    sizes = [project["Kloc+"] for project in history if project["Kloc+"] is not None]
    log_size_span = math.log1p(max(sizes)) - math.log1p(min(sizes))

    ranked = sorted(
        ((distance(proposal, past, ratings, log_size_span), past) for past in history),
        key=lambda match: match[0],
    )
    matches = ranked[:PEER_COUNT]
    peers = [past for _, past in matches]
    effort = median(past["Effort-"] for past in peers if past["Effort-"] is not None)
    defects = median(past["Defects-"] for past in peers if past["Defects-"] is not None)
    typical_size = median(sizes)
    typical_effort = median(
        past["Effort-"] for past in history if past["Effort-"] is not None
    )

    print("NASA software budget review")
    print(f"Project {DEMO_PROJECT} is a stand-in for a new proposal. Its recorded")
    print("size stands in for planned size. Its outcomes are held out of the review.")
    print()
    print("1. Why the effort estimate is high")
    print(f"The estimate is {effort:,.1f} staff-months, the median of the three")
    print(f"closest projects. The historical median is {typical_effort:,.1f} staff-months.")
    print(f"The proposed scope is {proposal['Kloc+']:g} thousand lines of code,")
    print(f"compared with a historical median of {typical_size:g} thousand.")
    for column, label in DRIVERS.items():
        rating = proposal[column]
        if rating in RATING_LABELS and all(past[column] == rating for past in peers):
            print(f"All three peers also had {RATING_LABELS[rating]} {label}.")
    print("These are shared conditions that make the peers relevant to the estimate.")
    print()
    print("2. Decision and the closest past projects")
    print(f"For this demo, assume limits of {EFFORT_CAP:,} staff-months and")
    print(f"{DEFECT_CAP:,} defects. The median peer outcome is {defects:,.0f} defects.")
    exceeded = []
    if effort > EFFORT_CAP:
        exceeded.append("effort")
    if defects > DEFECT_CAP:
        exceeded.append("defect")
    if exceeded:
        print("Recommendation — reject as submitted.")
        print(f"The estimates exceed the assumed {' and '.join(exceeded)} limits.")
    else:
        print("Recommendation — advance for review. Both estimates are within the limits.")

    print()
    print(f"{'Project':>7}  {'Year':>4}  {'Code (KLOC)':>11}  "
          f"{'Staff-months':>12}  {'Defects':>8}  {'Distance':>8}")
    for gap, past in matches:
        effort_text = "unknown" if past["Effort-"] is None else f"{past['Effort-']:,.1f}"
        defect_text = "unknown" if past["Defects-"] is None else f"{past['Defects-']:,.0f}"
        size_text = "unknown" if past["Kloc+"] is None else f"{past['Kloc+']:g}"
        year = past["YearX"]
        year_text = "?" if year is None else f"{year:.0f}"
        print(f"{past['idX']:>7}  {year_text:>4}  {size_text:>11}  "
              f"{effort_text:>12}  {defect_text:>8}  {gap:>8.3f}")
    print()
    print("Smaller distances mean closer matches. Code size on a log scale")
    print("counts for half the distance and differences in project ratings count")
    print("for the other half. Missing inputs count as differences. Identifiers,")
    print("year, effort, defects and elapsed months are outside the match score.")


if __name__ == "__main__":
    main()
