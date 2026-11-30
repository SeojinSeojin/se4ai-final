"""Estimate development effort and defects from NASA93 project ratings."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        help='Project ratings as JSON, for example \'{"rely": "h", "team": "vh"}\'. '
        "Omitted ratings use the most common historical value.",
    )
    args = parser.parse_args()

    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    projects = pd.read_csv(path, skipinitialspace=True, dtype=str)
    projects = projects.apply(lambda column: column.str.strip()).replace("?", np.nan)
    for name in projects:
        if name[0].isupper() and not name.endswith("X"):
            projects[name] = pd.to_numeric(projects[name])

    features = [name for name in projects if not name.endswith(("X", "+", "-"))]
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if name[0].islower()]
    ratings = projects[features]

    supplied = {}
    if args.profile is not None:
        try:
            supplied = json.loads(args.profile)
        except json.JSONDecodeError as error:
            parser.error(str(error))
        if not isinstance(supplied, dict) or supplied.keys() - set(features):
            parser.error("--profile must be a JSON object using these fields: " + ", ".join(features))
        for name, value in supplied.items():
            if value is None or value == "?":
                supplied[name] = np.nan
            elif value not in ratings[name].dropna().tolist():
                parser.error(f"Unrecognized rating for {name}: {value!r}")

    proposal = ratings.mode().iloc[[0]].copy()
    for name, value in supplied.items():
        proposal.loc[proposal.index[0], name] = value

    preprocessing = ColumnTransformer([
        ("numbers", SimpleImputer(strategy="median"), numeric),
        ("ratings", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    estimator = make_pipeline(
        preprocessing,
        RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=42),
    )

    # Keep identical rating profiles together when measuring historical errors.
    groups = pd.util.hash_pandas_object(ratings, index=False)
    estimates = {}
    errors = {}
    for target in ["Effort-", "Defects-"]:
        observed = projects[target].notna()
        inputs = ratings.loc[observed]
        outcomes = projects.loc[observed, target]
        predicted = cross_val_predict(
            estimator, inputs, outcomes, groups=groups[observed], cv=GroupKFold(5),
        )
        errors[target] = np.mean(np.abs(outcomes - predicted))
        estimator.fit(inputs, outcomes)
        estimates[target] = estimator.predict(proposal)[0]

    if supplied:
        print("Using the supplied project ratings and historical defaults for missing ratings.")
    else:
        print("No project ratings were supplied. These preliminary estimates use the")
        print("most common historical value for each project rating.")
    print(f"Development budget: about {estimates['Effort-']:,.0f} staff-months.")
    print(f"QA planning: expect about {estimates['Defects-']:,.0f} defects.")
    print(f"Across held-out historical projects, estimates missed by an average of "
          f"{errors['Effort-']:,.0f} staff-months and {errors['Defects-']:,.0f} defects.")
    print("To turn the defect estimate into a tester count, use your team's")
    print("defect-handling capacity over the planned QA window.")


if __name__ == "__main__":
    main()
