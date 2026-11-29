"""Compare historical team and process setups with a limited outcome lookup budget."""

import numpy as np
import pandas as pd

from demo_nasa93_01_remember import DATA, DRIVERS, RATINGS
from demo_nasa93_04_flow import BATCH, OUTCOMES, SIZE, START, make_model, review_limits


SETUP = ["team", "pmat", "tool"]
FIELDS = [SIZE, *DRIVERS]
MAX_LOOKUPS = 35
STABLE_UPDATES = 2


def winners(model, candidates, budget, scales):
    estimates = [
        pd.DataFrame(model.predict(group), index=group.index, columns=OUTCOMES)
        for group in candidates
    ]
    overall, flight = estimates
    balanced = (overall / scales).mean(axis=1).idxmin()
    affordable = flight.loc[flight[OUTCOMES[0]] <= budget]
    safest = next(iter(affordable.sort_values(OUTCOMES[::-1]).index), None)
    return (balanced, safest), estimates


def main():
    projects = pd.read_csv(DATA, skipinitialspace=True, na_values="?")
    profiles = projects[["idX", *FIELDS]].dropna(subset=[SIZE])
    setups = profiles[SETUP].dropna().drop_duplicates().reset_index(drop=True)
    typical = profiles[FIELDS].mode().iloc[0]
    typical[SIZE] = profiles[SIZE].median()
    comparison = pd.DataFrame([typical] * len(setups)).reset_index(drop=True)
    comparison[SETUP] = setups
    candidates = (comparison, comparison.assign(rely="h"))

    remaining = profiles["idX"].drop_duplicates().sample(frac=1, random_state=42)
    requested = remaining.iloc[:START]
    history = projects.iloc[:0]
    model = make_model()
    previous = None
    stable = 0
    lookups = 0
    while len(requested):
        rows = profiles.index[profiles["idX"].isin(requested)]
        checked = projects.loc[rows].dropna(subset=OUTCOMES)
        history = pd.concat([history, checked])
        remaining = remaining.drop(requested.index)
        lookups += len(requested)
        if previous is None:
            # Keep the initial budget and scoring weights fixed across rounds.
            _, (budget, _) = review_limits(history)
            scales = history[OUTCOMES].median().clip(lower=1)
        model.fit(history[FIELDS], history[OUTCOMES])
        choice, estimates = winners(model, candidates, budget, scales)
        stable = stable + 1 if choice == previous else 0
        if stable >= STABLE_UPDATES or lookups >= MAX_LOOKUPS or remaining.empty:
            break
        previous = choice

        # Open files where the trees disagree most, counting repeated IDs once.
        unseen = profiles.loc[profiles["idX"].isin(remaining)]
        features = model[0].transform(unseen[FIELDS])
        tree_estimates = np.array([tree.predict(features) for tree in model[-1].estimators_])
        disagreement = (tree_estimates.std(axis=0) / scales.to_numpy()).mean(axis=1)
        ranked = unseen.assign(disagreement=disagreement).sort_values(
            "disagreement", ascending=False, kind="stable"
        )["idX"].drop_duplicates()
        requested = ranked.iloc[:min(BATCH, MAX_LOOKUPS - lookups)]
        requested = remaining.loc[remaining.isin(requested)]

    print(f"Opened results for {lookups} of {profiles['idX'].nunique()} project IDs in this replay "
          f"({START} sampled first, then up to {BATCH} at a time where estimates disagreed most).")
    if stable >= STABLE_UPDATES:
        print(f"Both decisions held through {STABLE_UPDATES} additional rounds, so we stopped.")
    else:
        print("The lookup allowance ended before both decisions held through two additional rounds.")
    print(f"Compared {len(setups)} historically observed combinations at {typical[SIZE]:.1f} thousand "
          "lines of code, with other project ratings fixed at typical values.")

    print("\nBest overall setup for a typical project")
    print("  Give effort and expected defects equal weight relative to their starting historical medians.")
    describe(setups, estimates[0], choice[0])

    print("\nFewest expected defects within budget for a new flight project")
    print(f"  Assume high required reliability and a cap of {budget:,.1f} staff-months, "
          "the starting projects' upper quartile of effort.")
    if choice[1] is None:
        print("  None of the compared setups meets the assumed effort cap.")
    else:
        describe(setups, estimates[1], choice[1])
        ranked = estimates[1].loc[estimates[1][OUTCOMES[0]] <= budget, OUTCOMES[1]].sort_values()
        if len(ranked) > 1:
            gap = ranked.iloc[1] - ranked.iloc[0]
            print(f"  The runner-up is only {gap:,.1f} expected defects away." if gap < 10
                  else f"  The runner-up has {gap:,.0f} more expected defects.")
    print("\nThese estimates compare historical patterns. Use the actual project size, ratings "
          "and budget before signing off.")


def describe(setups, estimates, selected):
    settings = ", ".join(
        f"{DRIVERS[field].lower()} {RATINGS.get(value, value)}"
        for field, value in setups.loc[selected].items()
    )
    effort, defects = estimates.loc[selected]
    print(f"  Use {settings}.")
    print(f"  Estimated effort is {effort:,.1f} staff-months with {defects:,.0f} expected defects.")


if __name__ == "__main__":
    main()
