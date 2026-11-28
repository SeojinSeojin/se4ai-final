"""Replay NASA software proposals and monitor estimate stability."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


MIN_HISTORY = 20
TOLERANCE = 0.10
STABLE_UPDATES = 3
LABELS = {"Kloc+": "delivered code", "Effort-": "staff-months", "Defects-": "defects"}


def make_estimator(features):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if not name[0].isupper()]
    preprocess = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("symbolic", OneHotEncoder(handle_unknown="ignore"), symbolic),
    ])
    regression = RandomForestRegressor(
        n_estimators=200, min_samples_leaf=3, random_state=42
    )
    return make_pipeline(
        preprocess,
        TransformedTargetRegressor(
            regressor=regression, func=np.log1p, inverse_func=np.expm1
        ),
    )


def decision(estimate, low, high, directions, goals):
    favorable = np.where(directions > 0, estimate >= high, estimate <= low)
    unfavorable = np.where(directions > 0, estimate < low, estimate > high)
    if unfavorable.any():
        reasons = ", ".join(LABELS[name] for name in goals[unfavorable])
        return f"REJECT ({reasons} outside the screening limits)"
    if favorable.any():
        return "APPROVE (within all limits and favorable on at least one measure)"
    return "QUESTION (within limits, but no measure meets a favorable benchmark)"


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    projects = pd.read_csv(path, skipinitialspace=True)
    for name in projects:
        if projects[name].dtype == object:
            projects[name] = projects[name].str.strip().replace("?", np.nan)
        if name[0].isupper():
            projects[name] = pd.to_numeric(projects[name])
    projects = projects.sort_values(["YearX", "idX"]).reset_index(drop=True)
    goals = projects.columns[projects.columns.str.endswith(("+", "-"))]
    features = [name for name in projects if not name.endswith(("X", "+", "-"))]
    directions = np.array([1 if name.endswith("+") else -1 for name in goals])

    print("NASA software proposal screening")
    print("Proposals are replayed by year. Outcomes from each year enter the history")
    print("after that year's proposals are screened, since only the year is recorded.")
    print("Before 20 complete outcomes are available, route proposals to manual review.")
    print("Screening uses historical lower and upper thirds as provisional limits.")
    print("Favor more delivered code, fewer staff-months, and fewer defects.")
    print()

    reference = None
    checkpoints = []
    for year, proposals in projects.groupby("YearX", sort=True):
        history = projects.loc[projects["YearX"] < year].dropna(subset=goals)
        print(f"{year} arrivals | {len(history)} prior projects with complete outcomes")
        if len(history) < MIN_HISTORY:
            for project_id in proposals["idX"]:
                print(f"  Proposal {project_id:>2}  QUESTION (too little completed history)")
            continue

        if reference is None:
            reference = history[features].copy()
            low, high = history[goals].quantile([1 / 3, 2 / 3]).to_numpy()
            print("  Screening limits fixed from this initial history.")
            for goal, lower, upper in zip(goals, low, high):
                print(f"    {LABELS[goal].capitalize()} benchmarks {lower:,.1f} and {upper:,.1f}")

        model = make_estimator(features).fit(history[features], history[goals])
        estimates = model.predict(proposals[features])
        for project_id, estimate in zip(proposals["idX"], estimates):
            values = dict(zip(goals, estimate))
            verdict = decision(estimate, low, high, directions, goals)
            print(f"  Proposal {project_id:>2}  {verdict} | "
                  f"{values['Effort-']:,.0f} staff-months, {values['Defects-']:,.0f} defects, "
                  f"{values['Kloc+']:,.1f} thousand lines of code")

        checkpoints.append((len(history), model.predict(reference)))

    # Include what Morgan would know after the final year's outcomes arrive.
    history = projects.dropna(subset=goals)
    if reference is None:
        print("\nEstimate stability: too little complete history to fit a model.")
        return
    if len(history) > checkpoints[-1][0]:
        model = make_estimator(features).fit(history[features], history[goals])
        checkpoints.append((len(history), model.predict(reference)))

    print("\nWhen did the estimates settle?")
    print(f"Check the same {len(reference)} early proposal profiles at each update.")
    print(f"Call estimates stable when all stay within {TOLERANCE:.0%} of the")
    print(f"starting estimates across {STABLE_UPDATES} updates to the completed history.")
    print("This measures consistency on those profiles. Accuracy is a separate question.")

    stable_counts = []
    for index in range(STABLE_UPDATES, len(checkpoints)):
        start = checkpoints[index - STABLE_UPDATES][1]
        recent = np.array([values for _, values in
                           checkpoints[index - STABLE_UPDATES + 1:index + 1]])
        largest_change = np.max(np.abs(recent - start) / np.maximum(1, np.abs(start)))
        count = checkpoints[index][0]
        settled = largest_change <= TOLERANCE
        print(f"  {count:>2} projects | largest change {largest_change:>6.1%} | "
              f"{'stable' if settled else 'still changing'}")
        if settled:
            stable_counts.append(count)

    final_count = checkpoints[-1][0]
    if stable_counts:
        print(f"First met the stability rule at {stable_counts[0]} completed projects.")
        if stable_counts[-1] != final_count:
            print(f"By {final_count} projects, the estimates were changing again.")
    else:
        print(f"No stable point was observed through {final_count} completed projects.")


if __name__ == "__main__":
    main()
