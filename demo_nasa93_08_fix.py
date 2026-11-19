"""Search historical planning ratings for small changes to two example projects."""

from itertools import combinations
from statistics import quantiles

import ezr
from demo_marketing_02_guess import NEIGHBORS, estimate
from demo_nasa93_01_remember import DATA, RATINGS
from demo_nasa93_05_blame import DRIVER_LABELS, rates
from demo_nasa93_07_choose import SETUP


PROPOSAL_ID = 93
BUGGY_PROJECT_ID = 16
EDITABLE = tuple(name for name in SETUP if name != "sced")
RATING_STEP = {rating: step for step, rating in enumerate(RATINGS)}


def edits(names, history, example):
    """Try subsets of the changes toward each observed management setup."""
    positions = [names.index(name) for name in EDITABLE]
    options = set()
    for row in history:
        differences = [(at, row[at]) for at in positions
                       if row[at] in RATINGS and example[at] in RATINGS
                       and row[at] != example[at]]
        for count in range(1, len(differences) + 1):
            options.update(combinations(differences, count))
    return sorted(options, key=lambda changes: (
        len(changes),
        sum(abs(RATING_STEP[example[at]] - RATING_STEP[value])
            for at, value in changes),
        changes,
    ))


def answer(table, example, records, target, unit, size_factor=1):
    names = (*table.names, "Rate-")
    history = [(*row, rate) for row, _, rate in records if row is not example]
    features = ("Kloc", *(col.txt for col in table.x))

    def forecast(profile):
        (rate,), count = estimate(names, history, profile, features, ("Rate-",))
        return rate * size_factor, count

    baseline, count = forecast(example)
    print(f"  Project {example[0]} starts at an estimated {baseline:,.2f} {unit} "
          f"against a target of {target:,.2f}.")
    print(f"  Each estimate averages the rates of {count} other projects with similar "
          "size and planning ratings.")
    if baseline <= target:
        print("  The estimate already meets the target.")
        return

    best = baseline
    for changes in edits(names, history, example):
        revised = list(example)
        for at, value in changes:
            revised[at] = value
        predicted, _ = forecast(revised)
        best = min(best, predicted)
        if predicted <= target:
            for at, value in changes:
                direction = "Raise" if RATING_STEP[value] > RATING_STEP[example[at]] else "Lower"
                print(f"  {direction} {DRIVER_LABELS[names[at]]} "
                      f"from {RATINGS[example[at]]} to {RATINGS[value]}.")
            label = "rating change" if len(changes) == 1 else "rating changes"
            print(f"  Estimated result after {len(changes)} {label} "
                  f"is {predicted:,.2f} {unit}.")
            return
    print(f"  The lowest estimate among the changes tried was {best:,.2f} {unit}. "
          "No candidate reached the target.")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    effort = rates(table, "Effort-")
    proposal, size, _ = next(item for item in effort if item[0][0] == PROPOSAL_ID)
    peers = [(kloc, rate) for row, kloc, rate in effort if row is not proposal]
    (budget_rate,), _ = estimate(("Kloc", "Rate-"), peers, (size, "?"),
                                 ("Kloc",), ("Rate-",))

    print("What's the smallest change that brings the proposal within budget?")
    print(f"  I chose archived project {PROPOSAL_ID} to illustrate a forecast overrun.")
    print(f"  Its provisional budget uses the average effort rate of the {NEIGHBORS} other projects")
    print("  closest in code size.")
    answer(table, proposal, effort, budget_rate * size, "staff-months", size)

    defects = rates(table, "Defects-")
    example, _, observed = next(item for item in defects if item[0][0] == BUGGY_PROJECT_ID)
    target = quantiles([rate for row, _, rate in defects if row is not example],
                       method="inclusive")[0]
    print("\nWhat's the cheapest change that brings the buggy team in line with the best?")
    print(f"  I chose project {example[0]} to illustrate a team with high defect density.")
    print(f"  It recorded {observed:,.2f} defects per 1,000 lines.")
    print("  The target is the cutoff for the lowest quarter of other projects by defect rate.")
    answer(table, example, defects, target, "defects per 1,000 lines")

    print("\nI tried changes toward management ratings seen on past projects while holding")
    print("size and other project ratings fixed. I ranked the options by how many")
    print("ratings move, then by the total number of levels they move. The archive has")
    print("no prices for those changes.")
    print("These estimates use historical comparisons. A rating change may have a different")
    print("effect in practice, and the defect counts cover all recorded bugs.")


if __name__ == "__main__":
    main()
