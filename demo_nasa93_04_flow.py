"""Replay proposal reviews and track how much the estimates change."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from demo_nasa93_02_guess import DATA, DRIVERS


SIZE = "Kloc+"
OUTCOMES = ["Effort-", "Defects-"]
START = 20
BATCH = 5
TOLERANCE = 0.10
COVERAGE = 0.90
FOLLOW_UPS = 3


def load_review_split():
    projects = pd.read_csv(DATA, skipinitialspace=True, na_values="?")
    projects.index += 2
    projects = projects.dropna(subset=[SIZE, *OUTCOMES])
    replay_rows, audit_rows = next(GroupShuffleSplit(
        n_splits=1, test_size=0.20, random_state=42,
    ).split(projects, groups=projects["idX"]))
    return projects.iloc[replay_rows], projects.iloc[audit_rows]


def make_model():
    ratings = list(DRIVERS)
    return make_pipeline(
        ColumnTransformer([
            ("size", "passthrough", [SIZE]),
            ("ratings", make_pipeline(
                SimpleImputer(strategy="most_frequent"),
                OneHotEncoder(handle_unknown="ignore"),
            ), ratings),
        ]),
        RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42),
    )


def review_limits(replay):
    ids = replay["idX"].unique()
    seed = replay.loc[replay["idX"].isin(ids[:START]), OUTCOMES]
    return seed.quantile([0.50, 0.75]).to_numpy()


def main():
    replay, audit = load_review_split()
    ids = replay["idX"].unique()
    fields = [SIZE, *DRIVERS]
    model = make_model()
    approve, reject = review_limits(replay)

    print("Which proposals should Morgan approve, question, or reject?")
    print(f"We start with {START} completed projects and score proposals in file order,")
    print(f"adding their results only after each group of up to {BATCH} projects is scored.")
    print("Repeated project IDs stay together. Delivered code size stands in for planned size.")
    print("The dataset's defect figures are estimates of expected defects.")
    print("For this demo, the starting projects' medians and upper quartiles set fixed limits.")
    print(f"  Approve if both estimates are at most {approve[0]:,.1f} staff-months "
          f"and {approve[1]:,.1f} defects.")
    print(f"  Reject if either estimate exceeds {reject[0]:,.1f} staff-months "
          f"or {reject[1]:,.1f} defects.")
    print("  Question every other proposal.")

    checkpoints = []
    for seen in [*range(START, len(ids), BATCH), len(ids)]:
        history = replay.loc[replay["idX"].isin(ids[:seen])]
        model.fit(history[fields], history[OUTCOMES])
        checkpoints.append((seen, model.predict(audit[fields])))
        arrivals = replay.loc[replay["idX"].isin(ids[seen:seen + BATCH])]
        if arrivals.empty:
            continue
        for (line, project), estimates in zip(
            arrivals["idX"].items(), model.predict(arrivals[fields])
        ):
            if np.any(estimates > reject):
                decision = "Reject"
            elif np.all(estimates <= approve):
                decision = "Approve"
            else:
                decision = "Question"
            effort, defects = estimates
            print(f"  Project {project:2} (CSV line {line:2})  {decision:8}  "
                  f"{effort:,.1f} staff-months, {defects:,.1f} expected defects")

    print("\nHow many completed projects does it take for estimates to settle?")
    print(f"We estimate the same {len(audit)} reserved proposals after every update.")
    print(f"Estimates count as settled if both figures change by at most {TOLERANCE:.0%}")
    print(f"for at least {COVERAGE:.0%} of those proposals at every later update,")
    print(f"with at least {FOLLOW_UPS} later updates to confirm.")
    for index, (seen, baseline) in enumerate(checkpoints[:-FOLLOW_UPS]):
        tolerance = TOLERANCE * np.maximum(np.abs(baseline), 1)
        agreement = min(
            np.mean((np.abs(later - baseline) <= tolerance).all(axis=1))
            for _, later in checkpoints[index + 1:]
        )
        if agreement >= COVERAGE:
            print(f"Estimates settled after {seen} completed projects in this replay.")
            break
    else:
        print(f"The replay reached {len(ids)} completed projects without confirming "
              "that estimates had settled.")


if __name__ == "__main__":
    main()
