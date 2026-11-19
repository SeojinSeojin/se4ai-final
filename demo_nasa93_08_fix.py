"""Find small changes to two NASA93 planning examples."""

from itertools import combinations
from pathlib import Path
from statistics import median, quantiles

import ezr
from demo_marketing_02_guess import neighbor_matches
from demo_nasa93_01_remember import RATINGS
from demo_nasa93_04_flow import LIMITS, TARGETS
from demo_nasa93_05_blame import LABELS, RATING_ORDER


LEVERS = ("pmat", "acap", "pcap", "apex", "plex", "ltex", "tool")
NEIGHBORS = 5
MAX_STEPS = 2
RATING_LABELS = {"vl": "very low", **RATINGS}


def upgrades(names, history, original):
    """Try observed higher ratings within a two-step allowance."""
    ranks = {rating: rank for rank, rating in enumerate(RATING_ORDER)}
    options = []
    for name in LEVERS:
        column = names.index(name)
        if original[column] not in ranks:
            continue
        observed = {row[column] for _, row in history}
        for rating in RATING_ORDER:
            steps = ranks[rating] - ranks[original[column]]
            if rating in observed and 0 < steps <= MAX_STEPS:
                options.append((column, rating, steps))

    for count in range(1, MAX_STEPS + 1):
        for edits in combinations(options, count):
            cost = sum(steps for _, _, steps in edits)
            if cost > MAX_STEPS or len({column for column, _, _ in edits}) != count:
                continue
            revised = original.copy()
            for column, rating, _ in edits:
                revised[column] = rating
            yield (cost, edits), revised


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    names = table.names
    project, year, size, effort, defects = map(
        names.index, ("idX", "YearX", "Kloc+", *TARGETS)
    )
    features = ("Kloc+", *(column.txt for column in table.x))
    history = [
        (number, row) for number, row in enumerate(table.rows)
        if "?" not in (row[year], row[size], row[effort], row[defects])
        and row[year] < 1980 and row[size] > 0
    ]

    def density(row):
        return row[defects] / row[size]

    def forecast(proposals):
        for change, _, matches in neighbor_matches(
            names, history, proposals, features, TARGETS[1]
        ):
            peers = [row for _, row in matches[:NEIGHBORS]]
            yield change, median(row[effort] for row in peers), median(map(density, peers))

    if len(history) < NEIGHBORS:
        print("Too few completed projects to estimate either change.")
        return
    budget = LIMITS[0]
    quality = quantiles([density(row) for _, row in history])[0]
    print(f"Two historical projects stand in for the proposal and the team. Forecasts "
          f"use the median of the {NEIGHBORS} closest projects completed before 1980, "
          "matched on code size and project ratings.")
    print(f"Each step up in a staffing, experience, process or tool rating counts as "
          f"one unit of change. We try up to {MAX_STEPS} steps using ratings found "
          "in the earlier projects. The search holds code size and requirements fixed.")

    for example, question in (
        (25, "What is the smallest change that gets the proposal within budget?"),
        (48, "What is the cheapest change that brings the team up to the best teams?"),
    ):
        print(f"\n{question}")
        original = next(row.copy() for row in table.rows if row[project] == example)
        original[effort] = original[defects] = "?"
        _, before_effort, before_density = next(forecast([(None, original)]))
        print(f"Example project {example} ({original[size]:g} thousand lines) starts "
              f"at {before_effort:,.0f} staff-months and {before_density:.2f} estimated "
              "defects per thousand lines.")

        trials = list(forecast(upgrades(names, history, original)))
        if example == 25:
            print(f"The cap is {budget:,} staff-months. Keep the estimated defect rate "
                  "at or below its starting level.")
            feasible = [trial for trial in trials
                        if trial[1] <= budget and trial[2] <= before_density]
            rank = lambda trial: (trial[0][0], trial[1], trial[2])
        else:
            print(f"The cutoff for the best historical quarter is {quality:.2f} estimated defects per "
                  "thousand lines. Aim for that rate or lower without raising "
                  "forecast staff-months.")
            feasible = [trial for trial in trials
                        if trial[2] <= quality and trial[1] <= before_effort]
            rank = lambda trial: (trial[0][0], trial[2], trial[1])

        if not feasible:
            print(f"No change within {MAX_STEPS} rating steps met both limits.")
            continue
        (cost, edits), after_effort, after_density = min(feasible, key=rank)
        print(f"The smallest change takes {cost} rating steps.")
        for column, rating, _ in edits:
            name = LABELS[names[column]].capitalize()
            print(f"  Raise {name.lower()} from {RATING_LABELS[original[column]]} "
                  f"to {RATING_LABELS[rating]}.")
        print(f"The revised forecast is {after_effort:,.0f} staff-months and "
              f"{after_density:.2f} estimated defects per thousand lines.")

    print("\nRating steps stand in for implementation cost. The defect figures are "
          "expert estimates, and the historical comparisons alone cannot establish "
          "how much these changes would save or how many bugs would ship.")


if __name__ == "__main__":
    main()
