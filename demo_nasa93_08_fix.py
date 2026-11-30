"""Find practical rating changes for an over-budget proposal and a buggy team."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from demo_nasa93_01_remember import DATA, DEFECTS, DRIVERS, EFFORT, RATINGS, SIZE
from demo_nasa93_02_guess import effort_defect_model
from demo_nasa93_04_flow import FEATURES, TARGETS
from demo_nasa93_07_choose import FLIGHT_SIZE, PROJECT, SETUP, flight_estimates


def setup_estimates(profile, setups, model):
    # Transplant only the setup, keeping the proposal's other ratings fixed.
    options = setups.reindex(columns=FEATURES).assign(**profile[FEATURES].drop(SETUP).to_dict())
    return flight_estimates(model, options).assign(changes=setups.ne(profile[SETUP]).sum(axis=1))


def print_fix(title, examples, baselines, setups, model, target, limit, priority):
    print(f"\n{title}")
    failing = baselines.loc[baselines[target].gt(limit)].sort_values(target, ascending=False)
    for line, baseline in failing.iterrows():
        profile = examples.loc[line]
        estimates = setup_estimates(profile, setups, model)
        feasible = estimates.loc[estimates[target].le(limit)]
        if not feasible.empty:
            break
    else:
        print("  No held-out example crosses the threshold and has a qualifying setup.")
        return

    print(f"  Example project {profile[PROJECT]} (CSV line {profile.name + 2}). "
          f"Current estimate — {baseline[EFFORT]:,.1f} staff-months and "
          f"{baseline[DEFECTS]:,.1f} recorded defects.")
    pick = feasible.sort_values(priority).iloc[0]
    count = int(pick["changes"])
    print(f"  Change {count} {'rating' if count == 1 else 'ratings'}.")
    changed = setups.loc[pick.name].ne(profile[SETUP])
    for field in changed.index[changed]:
        old = RATINGS.get(profile[field], "unknown")
        new = RATINGS[setups.at[pick.name, field]]
        print(f"    {DRIVERS[field].capitalize()} from {old} to {new}.")
    print(f"  Revised estimate — {pick[EFFORT]:,.1f} staff-months and "
          f"{pick[DEFECTS]:,.1f} recorded defects.")


def main():
    records = pd.read_csv(DATA, skipinitialspace=True, na_values="?")
    records = records.dropna(subset=[SIZE, *TARGETS]).loc[lambda rows: rows[SIZE].gt(0)]
    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train, test = next(split.split(records, groups=records[PROJECT]))
    history, examples = records.iloc[train], records.iloc[test]
    rates = history[TARGETS].div(history[SIZE], axis=0)
    model = effort_defect_model().fit(
        history[FEATURES], np.column_stack([history[[SIZE, *TARGETS]], rates])
    )
    estimates = flight_estimates(model, examples[FEATURES])
    setups = history[SETUP].dropna().drop_duplicates()
    benchmarks = rates.groupby(history[PROJECT]).median() * FLIGHT_SIZE
    budget = benchmarks[EFFORT].quantile(0.75)
    quality = benchmarks[DEFECTS].quantile(0.25)

    print(f"NASA software planning examples at {FLIGHT_SIZE:,} thousand lines of code")
    print("  With no proposal or team ratings supplied, we use held-out project profiles.")
    print("  We try historically observed team and process setups at the same scope")
    print("  and keep the other project ratings fixed.")
    print(f"  Example budget ceiling is {budget:,.1f} staff-months (historical 75th percentile).")
    print(f"  Best-team benchmark is {quality:,.1f} recorded defects (historical 25th percentile).")
    print("  Both thresholds use historical project rates scaled to the same scope.")

    print("  For each question, we show the highest estimate above the threshold")
    print("  for which an observed setup reaches the target.")

    print_fix("What is the smallest change that brings the proposal within budget?",
              examples, estimates, setups, model, EFFORT, budget, ["changes", EFFORT, DEFECTS])
    print_fix("What is the cheapest change that brings defects down to the best-team benchmark?",
              examples, estimates, setups, model, DEFECTS, quality, [EFFORT, "changes", DEFECTS])
    print("\n  Smallest means fewest rating changes. Cheapest means lowest predicted")
    print("  development effort. The archive has no prices for making the changes.")
    print("  These estimates reflect historical associations and use total recorded defects.")


if __name__ == "__main__":
    main()
