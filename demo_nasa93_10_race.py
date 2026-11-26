"""Backtest effort estimates and compare staffing advice on historical analogs."""

import csv
from math import exp, log
from pathlib import Path
from statistics import linear_regression, mean, median

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
EFFORT = "Effort-"
DEFECTS = "Defects-"
STAFF = ("acap", "pcap")
TOP = ("vh", "vh")
NEIGHBORS = 5


def load_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = [name for name in reader.fieldnames if not name.endswith("X")]
        projects = []
        for record in reader:
            project = {}
            for name in columns:
                raw = record[name].strip()
                project[name] = (
                    None if raw == "?" else float(raw) if name[0].isupper() else raw
                )
            if project[SIZE] is not None and project[SIZE] > 0:
                projects.append(project)
        drivers = [name for name in columns if not name.endswith(("+", "-"))]
    return projects, drivers


def observed(projects, outcome):
    return [row for row in projects if row[outcome] is not None and row[outcome] > 0]


def size_curve(projects, outcome):
    return linear_regression(
        [log(row[SIZE]) for row in projects],
        [log(row[outcome]) for row in projects],
    )


def distance(project, peer, drivers):
    ratings = [(project[name], peer[name]) for name in drivers
               if project[name] is not None and peer[name] is not None]
    mismatch = mean(left != right for left, right in ratings) if ratings else 0
    return abs(log(project[SIZE] / peer[SIZE])) + mismatch


def analog_estimate(project, training, drivers, outcome, slope):
    peers = sorted(training, key=lambda row: distance(project, row, drivers))
    return median(row[outcome] * (project[SIZE] / row[SIZE]) ** slope
                  for row in peers[:NEIGHBORS])


def effort_race(projects, drivers):
    rows = observed(projects, EFFORT)
    errors = [[], [], []]
    for index, project in enumerate(rows):
        training = rows[:index] + rows[index + 1:]
        slope, intercept = size_curve(training, EFFORT)
        rate = median(row[EFFORT] / row[SIZE] for row in training)
        estimates = (
            rate * project[SIZE],
            exp(intercept + slope * log(project[SIZE])),
            analog_estimate(project, training, drivers, EFFORT, slope),
        )
        for errors_for_rule, estimate in zip(errors, estimates):
            errors_for_rule.append(abs(estimate - project[EFFORT]))

    print("1. Does the effort estimate beat code size alone?")
    print(f"Estimated each of {len(rows)} projects using the other projects. "
          "All three estimates use the same recorded code size, treated as the planning estimate.")
    print("Mean absolute error, in staff-months (lower is better)")
    scores = [mean(values) for values in errors]
    labels = ("Size × historical median staff-months per thousand lines",
              "Size alone with a fitted scaling curve",
              f"Size and project ratings from the {NEIGHBORS} closest past projects")
    for label, score in zip(labels, scores):
        print(f"  {label:<66} {score:,.1f}")
    for label, score in zip(("the fixed-rate rule", "the fitted size-only curve"), scores):
        if scores[-1] == score:
            print(f"The estimate using project ratings ties {label}.")
        elif score:
            change = 100 * (scores[-1] - score) / score
            direction = "more" if change > 0 else "less"
            print(f"The estimate using project ratings has {abs(change):.1f}% "
                  f"{direction} error than {label}.")
        else:
            print(f"{label.capitalize()} has zero error and beats the ratings-based estimate.")


def staff_profile(project):
    return tuple(project[name] for name in STAFF)


def staffing_race(projects, drivers):
    complete = [row for row in observed(observed(projects, EFFORT), DEFECTS)
                if None not in staff_profile(row)]
    top = [row for row in complete if staff_profile(row) == TOP]
    alternatives = [row for row in complete if staff_profile(row) != TOP]
    context = [name for name in drivers if name not in STAFF]
    choices = {"Always top-rated": [0, 0], "Use project ratings": [0, 0]}
    pairs = 0
    disagreements = 0
    for first in top:
        # Match on requirements and size without looking at the pair's outcomes.
        candidates = [
            row for row in alternatives
            if all(first[name] is not None and first[name] == row[name]
                   for name in ("rely", "cplx"))
            and 0.5 <= row[SIZE] / first[SIZE] <= 2
        ]
        if not candidates:
            continue
        second = min(candidates, key=lambda row: distance(first, row, context))
        alternatives.remove(second)
        training = [row for row in complete if row is not first and row is not second]
        alternative = first | dict(zip(STAFF, staff_profile(second)))

        predictions = []
        actual = []
        for outcome in (EFFORT, DEFECTS):
            slope, _ = size_curve(training, outcome)
            predictions.append((
                analog_estimate(first, training, drivers, outcome, slope),
                analog_estimate(alternative, training, drivers, outcome, slope),
            ))
            actual.append((first[outcome], second[outcome] * (first[SIZE] / second[SIZE]) ** slope))

        # Switch only when the alternative is predicted to improve both outcomes.
        switch = all(other < best for best, other in predictions)
        disagreements += switch
        pairs += 1
        for label, selected in (("Always top-rated", 0), ("Use project ratings", int(switch))):
            for index, outcomes in enumerate(actual):
                choices[label][index] += outcomes[selected] < outcomes[1 - selected]

    print("\n2. Is the staffing advice better than always assigning top-rated people?")
    print(f"Only {len(top)} of {len(complete)} projects with usable results had both "
          "very-high-rated analysts and very-high-rated programmers.")
    print(f"Found {pairs} distinct historical pairs with the same reliability requirement "
          "and complexity rating, and code sizes within a factor of two.")
    if not pairs:
        print("There is too little comparable evidence to tell which staffing rule is better.")
        return
    print("For each held-out pair, the advice changes staffing only if the other rating "
          "combination is predicted to cut both effort and defects.")
    print(f"The advice differed from the always-top rule on {disagreements} of {pairs} pairs.")
    print("Number of pairs where each rule picked the project with the lower result, "
          "after adjusting both projects to the same size")
    for label, (effort_wins, defect_wins) in choices.items():
        print(f"  {label:<22} {effort_wins}/{pairs} for staff-months, "
              f"{defect_wins}/{pairs} for defects")
    if not disagreements:
        print("The advice showed no advantage here because it made the same choices.")
    print("These few historical comparisons cannot establish that either rule would "
          "produce better results on the same new project. The teams were assigned "
          "to different projects, and the archive does not record staffing costs or availability.")


def main():
    projects, drivers = load_projects()
    effort_race(projects, drivers)
    staffing_race(projects, drivers)


if __name__ == "__main__":
    main()
