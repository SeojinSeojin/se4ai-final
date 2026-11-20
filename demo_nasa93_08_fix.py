"""Find small setup changes at historically observed rating levels for two NASA93 examples."""

from itertools import combinations

import pandas as pd
from sklearn.model_selection import train_test_split

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE
from demo_nasa93_02_guess import make_estimator, proposal_drivers
from demo_nasa93_05_blame import LEVELS, RATINGS
from demo_nasa93_07_choose import SETUP

DENSITY = "defect density"
STEPS = {level: rank for rank, level in enumerate(LEVELS)}


def recommend(profile, setups, models, target, limit, unit):
    original = profile.iloc[0]
    edits = [(rating, level) for rating in SETUP for level in setups[rating].unique()
             if STEPS[level] > STEPS[original[rating]]]
    pairs = [dict(pair) for pair in combinations(edits, 2) if pair[0][0] != pair[1][0]]
    changes = [{}] + [dict([edit]) for edit in edits] + pairs
    candidates = pd.DataFrame([{**original, **change} for change in changes])
    steps = [sum(STEPS[level] - STEPS[original[rating]]
                 for rating, level in change.items()) for change in changes]

    estimates = pd.DataFrame({name: model.predict(candidates)
                              for name, model in models.items()})
    baseline = estimates.at[0, target]
    print(f"Example uses CSV line {profile.index[0]}. The current estimate is "
          f"{baseline:,.1f} {unit}, against a target of {limit:,.1f}.")
    if baseline <= limit:
        print("The current setup already meets the target.")
        return

    options = estimates.iloc[1:].assign(steps=steps[1:])
    feasible = options.loc[options[target].le(limit)]
    if feasible.empty:
        print("None of the tested upgrades meets this target.")
        if len(options):
            print(f"The best tested estimate was {options[target].min():,.1f} {unit}.")
        return

    # Break equal-cost ties by projected effort, then by the requested outcome.
    order = ["steps", EFFORT] if target == EFFORT else ["steps", EFFORT, target]
    best = feasible.sort_values(order).iloc[0]
    revised = candidates.loc[best.name]
    print(f"The minimum total across qualifying changes is {best['steps']:.0f} on the rating scale.")
    for rating in SETUP:
        if revised[rating] != original[rating]:
            print(f"  Raise {RATINGS[rating]} from {LEVELS[original[rating]]} "
                  f"to {LEVELS[revised[rating]]}.")
    print(f"With those changes, the estimate is {best[target]:,.1f} {unit}.")
    if target == DENSITY:
        print(f"Estimated project effort moves from {estimates.at[0, EFFORT]:,.1f} "
              f"to {best[EFFORT]:,.1f} staff-months.")


def main():
    projects = pd.read_csv(DATA, skipinitialspace=True, na_values="?")
    projects.index += 2
    drivers = proposal_drivers(projects)
    usable = projects.loc[projects[SIZE].gt(0)].dropna(subset=[EFFORT, DEFECTS]).copy()
    usable[DENSITY] = usable[DEFECTS] / usable[SIZE]
    history, examples = train_test_split(usable, test_size=0.25, random_state=42)
    models = {target: make_estimator(drivers).fit(history[drivers], history[target])
              for target in (EFFORT, DENSITY)}
    setups = history[SETUP].dropna().drop_duplicates()
    profiles = examples.dropna(subset=SETUP)[drivers]

    print("No live proposal, team ratings, or approved budget were supplied. "
          "These answers use examples held back from model training.")
    print("We test team and process upgrades to levels seen in past projects, changing up to two ratings and keeping other "
          "ratings fixed. Each step on a rating scale counts equally because "
          "the data give no prices for making these changes.")

    print("\n1. What is the smallest change that brings the proposal within budget?")
    print("We assume a planning ceiling of 900 staff-months for this proposal.")
    proposal = profiles.loc[[80]]
    recommend(proposal, setups, models, EFFORT, 900,
              "staff-months")

    print("\n2. What is the cheapest change that brings the team in line with our best teams?")
    print("The quality target is the cutoff for the historical quarter with the "
          "fewest expected defects per 1,000 lines.")
    team = profiles.loc[[17]]
    recommend(team, setups, models, DENSITY, history[DENSITY].quantile(0.25),
              "expected defects per 1,000 lines")
    print("\nNASA93 records expert defect estimates. These model comparisons "
          "show how the forecasts change under different ratings.")


if __name__ == "__main__":
    main()
