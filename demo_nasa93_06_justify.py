"""Explain an illustrative NASA93 budget decision using historical analogs."""

import csv
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
EFFORT_LIMIT = 1000
DEFECT_LIMIT = 2000
NEIGHBOR_COUNT = 5


def load_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        columns = reader.fieldnames
        projects = []
        for raw in reader:
            project = {}
            for name in columns:
                value = raw[name].strip()
                if value == "?":
                    project[name] = None
                else:
                    project[name] = float(value) if name[0].isupper() else value
            projects.append(project)
    return columns, projects


def nearest_projects(proposal, history, columns):
    # Kloc+ is a goal in MOOT. Here its value is supplied as planned scope.
    ratings = [name for name in columns if not name.endswith(("X", "+", "-"))]
    features = ["Kloc+", *ratings]
    spans = {}
    for name in features:
        if name[0].isupper():
            values = [row[name] for row in history if row[name] is not None]
            spans[name] = max(values) - min(values) if values else 0

    def distance(project):
        differences = []
        for name in features:
            planned, past = proposal[name], project[name]
            if planned is None or past is None:
                gap = 1.0
            elif name in spans and spans[name]:
                gap = min(1.0, abs(planned - past) / spans[name])
            else:
                gap = float(planned != past)
            differences.append(gap)
        # Give scope as much influence as all project ratings combined.
        return (differences[0] + sum(differences[1:]) / len(ratings)) / 2

    return sorted(history, key=lambda row: (distance(row), int(row["idX"])))[:NEIGHBOR_COUNT]


def main():
    columns, projects = load_projects()
    example = next(row for row in projects if row["idX"] == "85")
    history = [
        row for row in projects
        if row is not example
        and row["Kloc+"] is not None and row["Kloc+"] > 0
        and row["Effort-"] is not None and row["Defects-"] is not None
    ]
    proposal = {
        name: example[name]
        for name in columns
        if name == "Kloc+" or not name.endswith(("X", "+", "-"))
    }
    scope = proposal["Kloc+"]
    neighbors = nearest_projects(proposal, history, columns)
    effort_rate = median(row["Effort-"] / row["Kloc+"] for row in neighbors)
    defect_rate = median(row["Defects-"] / row["Kloc+"] for row in neighbors)
    effort = scope * effort_rate
    defects = scope * defect_rate
    typical_scope = median(row["Kloc+"] for row in history)
    typical_rate = median(row["Effort-"] / row["Kloc+"] for row in history)

    print("NASA93 budget review for Morgan")
    print("Illustration using project 85's recorded scope and ratings as proposal inputs.")
    print("Its actual effort and defects are held out of the estimate and comparisons.")
    print()
    print("Why the estimate is high")
    print(f"Estimated effort is {effort:,.0f} staff-months for {scope:g} thousand lines "
          f"of code. A typical project in this history had {typical_scope:g} thousand lines.")
    print(f"The closest projects took a median of {effort_rate:.1f} staff-months "
          f"per thousand lines, compared with {typical_rate:.1f} across the history.")
    print("The estimate applies that higher historical rate to the larger scope. "
          "It assumes effort scales with code size within this comparison.")
    print()
    print("Budget decision and comparable projects")
    print(f"Illustrative approval limits are {EFFORT_LIMIT:,} staff-months and "
          f"{DEFECT_LIMIT:,} defects. Either limit can trigger a rejection.")
    decision = "Reject as submitted" if effort > EFFORT_LIMIT or defects > DEFECT_LIMIT else "Approve"
    print(f"{decision}. Estimated effort is {effort:,.0f} staff-months and the "
          f"estimated defect count is {defects:,.0f}, using the same method.")
    print("Closest completed projects, ranked by code size and project ratings.")
    print("Size carries half the weight and the ratings share the other half.")
    print(f"{'Project':>7} {'1,000 lines':>12} {'Staff-months':>14} {'Defects':>8}")
    for row in neighbors:
        print(f"{row['idX']:>7} {row['Kloc+']:>12g} "
              f"{row['Effort-']:>14,.1f} {row['Defects-']:>8,.0f}")
    over_effort = sum(row["Effort-"] > EFFORT_LIMIT for row in neighbors)
    over_defects = sum(row["Defects-"] > DEFECT_LIMIT for row in neighbors)
    print(f"{over_effort} of {len(neighbors)} exceeded the effort limit and "
          f"{over_defects} of {len(neighbors)} exceeded the defect limit.")


if __name__ == "__main__":
    main()
