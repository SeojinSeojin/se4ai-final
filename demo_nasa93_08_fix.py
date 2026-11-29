"""Find small changes to NASA software project plans."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from demo_nasa93_01_remember import load_customers
from demo_nasa93_02_guess import proposal_model
from demo_nasa93_05_blame import LEVELS, RATINGS
from demo_nasa93_07_choose import DEFECTS, EFFORT, SETUP, SIZE, TARGETS, estimate


def options(model, history, source):
    bundles = history[SETUP].dropna().drop_duplicates().reset_index(drop=True)
    plans = source.loc[source.index.repeat(len(bundles))].set_axis(bundles.index)
    plans[SETUP] = bundles
    current = source.iloc[0]
    # Missing source ratings cannot establish the size of a change.
    for field in SETUP:
        if pd.isna(current[field]):
            plans[field] = current[field]
    changes = plans[SETUP].ne(current[SETUP]) & current[SETUP].notna()
    result = estimate(model, plans)
    result["changes"] = changes.sum(axis=1)
    return plans, result.loc[result["changes"].gt(0)]


def show_fix(plans, results, source, ranking):
    if results.empty:
        print("None of the historical setups tested meets this target at the same scope.")
        return

    winner = results.sort_values(ranking, kind="stable").iloc[0]
    for field in SETUP:
        old, new = source.iloc[0][field], plans.at[winner.name, field]
        if pd.notna(old) and old != new:
            print(f"  Change {RATINGS[field]} from {LEVELS[old]} to {LEVELS[new]}.")
    print(f"Estimated result is {winner[EFFORT]:,.1f} staff-months and "
          f"{winner[DEFECTS]:,.1f} recorded defects per thousand lines.")


def main():
    projects = load_customers("nasa93dem.csv").dropna(subset=[SIZE, *TARGETS])
    projects = projects.loc[projects[SIZE].gt(0) & projects[EFFORT].gt(0)]
    train, held_out = train_test_split(projects, test_size=15, random_state=42)
    history, model = proposal_model(train)
    profiles, _ = proposal_model(held_out)
    historical_density = train[DEFECTS] / train[SIZE]
    model.fit(history, train[TARGETS].assign(**{DEFECTS: historical_density}))
    forecasts = estimate(model, profiles)
    density = forecasts[DEFECTS]

    print("The examples use project profiles held out of model training. "
          "Each option keeps code size and project requirements fixed and uses a "
          "combination of team and process ratings seen in the training archive.")

    print("\n1. Smallest change to bring an over-budget proposal into line")
    typical_effort = LinearRegression().fit(np.log(train[[SIZE]]), np.log(train[EFFORT]))
    budgets = np.exp(typical_effort.predict(np.log(profiles[[SIZE]])))
    overruns = forecasts[EFFORT] - budgets
    line = overruns.loc[overruns.gt(0)].idxmin()
    proposal = profiles.loc[[line]]
    budget = budgets[profiles.index.get_loc(line)]
    print(f"Project {projects.at[line, 'idX']} is the example closest to its cap while "
          f"still over it. At {proposal.at[line, SIZE]:g} thousand lines, it is estimated "
          f"at {forecasts.at[line, EFFORT]:,.1f} staff-months against a demo cap of "
          f"{budget:,.1f}, based on typical historical effort for that code size.")
    print("Smallest means changing the fewest planning ratings.")
    plans, results = options(model, history, proposal)
    show_fix(plans, results.loc[results[EFFORT].le(budget)], proposal,
             ["changes", EFFORT, DEFECTS])

    print("\n2. Cheapest route to the best teams' defect rate")
    target = historical_density.quantile(0.25)
    team = profiles.loc[[density.idxmax()]]
    line = team.index[0]
    size = team.at[line, SIZE]
    print(f"The example with the highest estimated defect rate is project "
          f"{projects.at[line, 'idX']} at {size:g} thousand lines. Its estimate is "
          f"{density.at[line]:,.1f} defects per thousand lines and "
          f"{forecasts.at[line, EFFORT]:,.1f} staff-months.")
    print(f"The best quarter of historical projects recorded {target:,.1f} defects per "
          "thousand lines or fewer. Cheapest means lowest estimated development effort.")
    plans, results = options(model, history, team)
    eligible = results.loc[results[DEFECTS].le(target)]
    if eligible.empty and not results.empty:
        print("The tested setups fall short of that benchmark. The closest option is:")
        show_fix(plans, results, team, [DEFECTS, EFFORT, "changes"])
    else:
        show_fix(plans, eligible, team, [EFFORT, "changes", DEFECTS])
    print("\nThese estimates reflect patterns in past projects. Use them to review the "
          "plan before changing staffing or committing a budget. Defect rates are based "
          "on recorded defects across the project.")


if __name__ == "__main__":
    main()
