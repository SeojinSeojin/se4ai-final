"""Compare NASA93 staffing and process options with limited outcome lookups."""

import math

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import train_test_split

from demo_nasa93_01_remember import DEFECTS, EFFORT, RATINGS, SIZE
from demo_nasa93_02_guess import load_projects, make_estimator
from demo_nasa93_04_flow import OUTCOMES, TOLERANCE
from demo_nasa93_05_blame import LABELS


SETUP = ["team", "pmat", "acap", "pcap", "tool"]
PLANNED_SIZE = 25
BUDGET = 500
START, BATCH, TRAIN_LIMIT, CHECK_SIZE = 12, 4, 32, 16
COVERAGE = 0.90


def estimates(model, inputs):
    return pd.DataFrame(
        model.predict(inputs).clip(min=0), index=inputs.index, columns=OUTCOMES
    )


def balanced_choice(scores):
    # At fixed scope, give equal weight to the proportional changes in both outcomes.
    return np.log1p(scores).mean(axis=1).idxmin()


def flight_choice(scores, effort_multiplier=1):
    affordable = scores.loc[(scores[EFFORT] + 1) * effort_multiplier - 1 <= BUDGET]
    return affordable.sort_values([DEFECTS, EFFORT]).index[0] if len(affordable) else None


def learn(pool, outcomes, ratings, general, flight):
    seen = pool.sample(n=START, random_state=42).index
    previous = None
    stable = 0
    while True:
        model = make_estimator(ratings).fit(pool.loc[seen], outcomes.loc[seen])
        general_scores, flight_scores = estimates(model, general), estimates(model, flight)
        first, second = balanced_choice(general_scores), flight_choice(flight_scores)
        picks = first, second
        forecasts = general_scores.loc[first].to_numpy()
        if second is not None:
            forecasts = np.r_[forecasts, flight_scores.loc[second].to_numpy()]
        if previous is not None and picks == previous[0] and np.all(
            np.abs(forecasts - previous[1]) <= TOLERANCE * np.maximum(previous[1], 1)
        ):
            stable += 1
        else:
            stable = 0
        if stable == 2 or len(seen) >= TRAIN_LIMIT:
            return model, len(seen), stable == 2
        previous = picks, forecasts

        # Open files from parts of the planning data that have little coverage.
        transform = model.regressor_[0].transform
        remaining = pool.drop(index=seen)
        distances = pairwise_distances(transform(remaining), transform(pool.loc[seen]))
        seen = seen.append(pd.Series(distances.min(axis=1), index=remaining.index)
                           .nlargest(BATCH).index)


def show_setup(options, scores, choice):
    row = options.loc[choice]
    print("  " + ", ".join(f"{RATINGS[row[field]]} {LABELS[field]}" for field in SETUP) + ".")
    print(f"  Estimated {scores.at[choice, EFFORT]:,.0f} staff-months "
          f"and {scores.at[choice, DEFECTS]:,.0f} recorded defects.")


def main():
    projects, ratings = load_projects()
    inputs = projects[[SIZE, *ratings]]
    pool, check = train_test_split(inputs, test_size=CHECK_SIZE, random_state=42)
    outcomes = projects[OUTCOMES]

    # Compare combinations recorded together in at least three project profiles.
    frequency = inputs.groupby(SETUP).size()
    setups = frequency[frequency.ge(3)].reset_index()[SETUP]
    general = setups.assign(**{SIZE: PLANNED_SIZE,
                              **dict.fromkeys([r for r in ratings if r not in SETUP], "n")})
    flight = general.assign(rely="vh", cplx="vh", time="vh")
    model, looked_up, settled = learn(pool, outcomes, ratings, general, flight)
    general_scores, flight_scores = estimates(model, general), estimates(model, flight)

    check_scores = estimates(model, check)
    ratios = (outcomes.loc[check.index] + 1) / (check_scores + 1)
    rank = math.ceil((len(check) + 1) * COVERAGE)
    margin = max(1, np.sort(ratios[EFFORT])[rank - 1])
    errors = (outcomes.loc[check.index] - check_scores).abs().median()

    print(f"Compared {len(setups)} staffing and process setups, each seen on at least "
          f"three projects, at {PLANNED_SIZE:,},000 planned lines of code.")
    print(f"The archive trial used {looked_up} project files for learning and "
          f"{len(check)} for checking, {looked_up + len(check)} of {len(projects)} in total.")
    print("We started with a random sample, then opened files with planning profiles "
          "least like those already reviewed.")
    print("Both provisional choices held steady and their estimates moved by at most "
          "10% over two successive updates." if settled else
          "We reached the lookup limit before both provisional choices and estimates settled.")
    print(f"On the separate check files, the median miss was "
          f"{errors[EFFORT]:,.0f} staff-months and {errors[DEFECTS]:,.0f} recorded defects.")

    print("\n1. Which setup gives the best balance of effort and defects?")
    show_setup(general, general_scores, balanced_choice(general_scores))
    print("  This choice gives equal weight to proportional reductions in effort "
          "and defects, with code size fixed and other planning ratings nominal.")

    print("\n2. Which setup gives the fewest defects within the flight budget?")
    print(f"  Assumed cap: {BUDGET:,} staff-months, with very high required reliability, "
          "complexity and runtime constraints. The archive has no flight/ground label.")
    print(f"  To allow for historical underestimates, we screen against a one-sided "
          f"90% effort bound from the check files (about {margin:.1f} times the estimate).")
    choice = flight_choice(flight_scores, margin)
    if choice is None:
        print("  No setup clears the budget with that margin. The cheapest estimate is:")
        show_setup(flight, flight_scores, flight_scores[EFFORT].idxmin())
    else:
        show_setup(flight, flight_scores, choice)
        upper_effort = (flight_scores.at[choice, EFFORT] + 1) * margin - 1
        print(f"  The budget screening figure is {upper_effort:,.0f} staff-months.")
    print("  The margin reflects the mixed archive. Flight-specific budget risk and "
          "mission success still need project-specific evidence.")
    print("\nEvery archived project had very high team cohesion. The archive can compare "
          "the other ratings, and the estimates describe historical associations.")


if __name__ == "__main__":
    main()
