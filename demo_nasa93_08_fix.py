"""Replay NASA projects to compare changes in team and process ratings."""

from itertools import combinations
from random import Random
from statistics import quantiles

import ezr
from demo_marketing_02_guess import NEIGHBORS
from demo_nasa93_01_remember import DATA, RATINGS
from demo_nasa93_02_guess import model
from demo_nasa93_05_blame import LABELS
from demo_nasa93_07_choose import SETUP


RATING_STEPS = {rating: step for step, rating in enumerate(RATINGS)}


def recommend(question, example, predict, packages, fields, goal, limit, unit):
    before = predict(example)
    print(f"\n{question}")
    print(f"  Example project {example[0]} is estimated at {before[goal]:,.1f} "
          f"{unit}. The target is {limit:,.1f} or less.")
    candidates = set()
    for package in packages:
        upgrades = tuple((name, at, example[at], new)
                         for (name, at), new in zip(fields, package)
                         if RATING_STEPS[new] > RATING_STEPS[example[at]])
        for count in range(1, len(upgrades) + 1):
            candidates.update(combinations(upgrades, count))

    options = []
    for changes in candidates:
        trial = example.copy()
        for _, at, _, new in changes:
            trial[at] = new
        estimate = predict(trial)
        steps = sum(RATING_STEPS[new] - RATING_STEPS[old]
                    for _, _, old, new in changes)
        options.append((steps, estimate[0], estimate[goal], changes))

    feasible = [option for option in options if option[2] <= limit]
    if feasible:
        steps, staff, after, changes = min(feasible)
        print(f"  Smallest change that meets the target in this comparison "
              f"takes {steps} rating {'step' if steps == 1 else 'steps'}.")
    elif options and min(option[2] for option in options) < before[goal]:
        steps, staff, after, changes = min(options, key=lambda option: (option[2], option))
        print(f"  None of the tested changes meets the target. "
              f"The best projected result takes {steps} rating {'step' if steps == 1 else 'steps'}.")
    else:
        print("  None of the tested changes improves the estimate.")
        return

    for name, _, old, new in changes:
        print(f"    {LABELS[name].capitalize()} from {RATINGS[old]} to {RATINGS[new]}.")
    print(f"  With those changes, the estimate is {after:,.1f} {unit}.")
    if goal == 1:
        print(f"  Estimated project effort goes from {before[0]:,.1f} to "
              f"{staff:,.1f} staff-months.")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    size, effort, defects = map(table.names.index, ("Kloc+", "Effort-", "Defects-"))
    fields = [(name, table.names.index(name)) for name in SETUP]
    projects = [row for row in table.rows
                if row[size] != "?" and row[size] > 0
                and "?" not in (row[effort], row[defects])
                and all(row[at] in RATINGS for _, at in fields)]
    Random(42).shuffle(projects)
    examples = [[*row, "?"] for row in projects[:13]]
    past = projects[13:]
    packages = sorted({tuple(row[at] for _, at in fields) for row in past})

    # Keep code size fixed and estimate defects per thousand lines directly.
    header = [*table.names, "DefectDensity-"]
    header[size] = "Kloc"
    history = [[*row, row[defects] / row[size]] for row in past]
    inputs = ["Kloc", *(col.txt for col in table.x)]
    goals = ("Effort-", "DefectDensity-")
    predict = model(header, history, inputs, goals)
    budget = quantiles([row[effort] for row in past], method="inclusive")[2]
    low_density = quantiles([row[-1] for row in history], method="inclusive")[0]
    best_team_estimates = [
        model(header, history[:i] + history[i + 1:], inputs, goals)(row)[1]
        for i, row in enumerate(history) if row[-1] <= low_density
    ]
    quality = quantiles(best_team_estimates, method="inclusive")[2]

    print(f"We use past projects as example proposals and estimate results from the "
          f"{NEIGHBORS} closest projects in a separate history of {len(past)}.")
    print("We keep code size and requirements fixed and test individual rating increases "
          "and combinations drawn from each historical setup. One step on any rating counts the same because "
          "implementation costs are unavailable. Ties favor lower estimated staff time.")

    for question, goal, limit, unit in (
        ("What is the smallest change that brings a proposal within budget?",
         0, budget, "staff-months"),
        ("What is the cheapest change that brings a buggy team up to the best teams?",
         1, quality, "defects per 1,000 lines"),
    ):
        example = max(examples, key=lambda row: predict(row)[goal])
        recommend(question, example, predict, packages, fields, goal, limit, unit)

    print("\nThe budget proxy is the historical upper quartile of effort. The quality "
          "target is the upper quartile of estimated defect rates among projects with "
          "the lowest quarter of recorded defect rates. Each of those projects was "
          "estimated without its own record. "
          "These estimates reflect historical comparisons. The actual effects of "
          "changing a rating and the cost to do so are unknown.")


if __name__ == "__main__":
    main()
