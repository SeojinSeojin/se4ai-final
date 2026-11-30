"""Find small staffing and process changes for two NASA software planning examples."""

from itertools import product

import math

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split

from demo_nasa93_01_remember import LEVELS, NASA_DATA, OUTCOMES, load_customers
from demo_nasa93_04_flow import estimate
from demo_nasa93_07_choose import DEFECTS, EFFORT, LABELS, SETUP, SIZE, TARGETS


RATING_NAMES = [name for level, name in LEVELS.items() if level != "Unknown"]


def options(profile, history, model):
    # Consider only improvements to ratings observed in the archive.
    levels = [sorted({profile[field], *history.loc[history[field].ge(profile[field]), field]})
              for field in SETUP]
    candidates = pd.DataFrame(product(*levels), columns=SETUP)
    candidates[SIZE] = profile[SIZE]
    candidates["rely"] = profile["rely"]
    predictions = np.expm1(model.predict(candidates[[SIZE, "rely", *SETUP]])).clip(0)
    candidates[TARGETS] = predictions
    candidates["steps"] = candidates[SETUP].sub(profile[SETUP]).sum(axis=1)
    return candidates


def report_fix(profile, candidates, target, limit):
    baseline = candidates.iloc[0]
    print(f"  CSV row {profile.name}, at {np.exp(profile[SIZE]):g} thousand lines "
          f"and {RATING_NAMES[int(profile['rely'])]} required reliability.")
    unit = "staff-months" if target == EFFORT else "reported defects"
    print(f"  Current estimate is {baseline[target]:,.1f} {unit}. "
          f"The target is {limit:,.1f}.")
    feasible = candidates.loc[candidates[target].le(limit)]
    if feasible.empty:
        print("  None of the tested changes reaches the target.")
        return
    chosen = feasible.sort_values(["steps", EFFORT, DEFECTS]).iloc[0]
    if chosen["steps"] == 0:
        print("  The current estimate already meets the target.")
        return
    steps = int(chosen["steps"])
    print(f"  The smallest qualifying change takes {steps} rating {'step' if steps == 1 else 'steps'}.")
    for field in SETUP:
        if chosen[field] != profile[field]:
            print(f"    Raise {LABELS[field]} from {RATING_NAMES[int(profile[field])]} "
                  f"to {RATING_NAMES[int(chosen[field])]}.")
    print(f"  With those changes, the model estimates {chosen[EFFORT]:,.1f} staff-months "
          f"and {chosen[DEFECTS]:,.1f} reported defects.")


def main():
    projects = load_customers(NASA_DATA)
    projects[OUTCOMES] = projects[OUTCOMES].apply(pd.to_numeric, errors="coerce")
    ratings = {level: i for i, level in enumerate(LEVELS) if level != "Unknown"}
    for field in ["rely", *SETUP]:
        projects[field] = projects[field].str.strip().map(ratings)
    projects = projects.loc[projects[SIZE].gt(0)].dropna(subset=[*OUTCOMES, "rely", *SETUP])
    projects[SIZE] = np.log(projects[SIZE])
    history, examples = train_test_split(projects, test_size=0.20, random_state=42)
    features = [SIZE, "rely", *SETUP]
    model = Ridge(alpha=1).fit(history[features], np.log1p(history[TARGETS]))
    typical = LinearRegression().fit(history[[SIZE]].to_numpy(), np.log1p(history[TARGETS]))
    expected = estimate(typical, np.exp(examples[SIZE]))
    historical_expected = estimate(typical, np.exp(history[SIZE]))
    budget = history[EFFORT].quantile(0.75)
    defect_ratio = (history[DEFECTS] / historical_expected[:, 1]).quantile(0.25)
    comparable = examples[SIZE].between(history[SIZE].min(), history[SIZE].max())
    proposal = examples.loc[comparable, SIZE].idxmax()
    size = np.exp(examples.at[proposal, SIZE])
    effort = estimate(typical, [size])[0, 0]
    team = (examples[DEFECTS] / expected[:, 1]).to_numpy().argmax()

    print("Two planning examples using held-out NASA projects. CSV row numbers count the header.")
    print("The estimates reflect historical associations.")

    print("\nWhat is the smallest scope cut that brings the proposal within budget?")
    print(f"  Use the largest held-out proposal within the historical size range (CSV row {proposal}).")
    print(f"  At {size:g} thousand lines, estimated effort is {effort:,.1f} staff-months.")
    print(f"  The example budget is {budget:,.1f} staff-months, the historical 75th percentile.")

    def gap(scope):
        return estimate(typical, [scope])[0, 0] - budget

    minimum = np.exp(history[SIZE].min())
    if effort <= budget:
        print("  The proposal already meets the budget.")
    elif gap(minimum) > 0:
        print("  No scope cut within the historical size range meets the budget.")
    else:
        affordable_lines = math.floor(brentq(gap, minimum, size) * 1000)
        cut = round(size * 1000) - affordable_lines
        print(f"  Defer at least {cut:,} lines of planned work, leaving {affordable_lines:,} lines.")
        print(f"  Estimated effort at that scope is {estimate(typical, [affordable_lines / 1000])[0, 0]:,.1f} staff-months.")

    print("\nWhat is the cheapest change that brings defects in line with our best teams?")
    print("  Keep scope and required reliability fixed. With no change prices in the archive,")
    print("  count each rating step equally and break ties by lower estimated effort.")
    print("  Use the held-out project with the highest reported defects relative to its size.")
    print("  The target is the best-quarter cutoff for past projects after adjusting for size.")
    profile = examples.iloc[team]
    print(f"  This project reported {profile[DEFECTS]:,.0f} defects.")
    report_fix(profile, options(profile, history, model), DEFECTS, expected[team, 1] * defect_ratio)


if __name__ == "__main__":
    main()
