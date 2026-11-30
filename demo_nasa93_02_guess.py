"""Estimate effort and defects for a proposed NASA software project."""

import argparse
from math import ceil, isfinite
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"


def read_projects():
    projects = pd.read_csv(DATA, dtype=str)
    for name in projects:
        projects[name] = projects[name].str.strip().replace("?", np.nan)
        if name[0].isupper() and not name.endswith("X"):
            projects[name] = pd.to_numeric(projects[name])
    return projects


def make_model(numeric, ratings):
    features = ColumnTransformer([
        ("numeric", make_pipeline(
            SimpleImputer(strategy="median"),
            FunctionTransformer(np.log1p),
            StandardScaler(),
        ), numeric),
        ("ratings", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), ratings),
    ])
    return TransformedTargetRegressor(
        regressor=make_pipeline(features, Ridge(alpha=10.0)),
        func=np.log1p,
        inverse_func=np.expm1,
    )


def estimate(projects, proposal, target, numeric, ratings, size_known):
    history = projects.dropna(subset=[target])
    inputs = history[proposal.columns]
    outcomes = history[target]
    model = make_model(numeric, ratings)
    errors = []
    folds = KFold(n_splits=5, shuffle=True, random_state=93)
    for train, test in folds.split(inputs):
        model.fit(inputs.iloc[train], outcomes.iloc[train])
        # Give each held-out proposal the same kinds of inputs available today.
        held_out = inputs.iloc[test].copy()
        held_out[ratings] = np.nan
        if not size_known:
            held_out[SIZE] = np.nan
        predicted = np.maximum(0, model.predict(held_out))
        errors.extend(np.abs(outcomes.iloc[test].to_numpy() - predicted))

    model.fit(inputs, outcomes)
    prediction = max(0, model.predict(proposal)[0])
    return prediction, np.median(errors), len(history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kloc", type=float, help="Estimated thousands of lines of code")
    args = parser.parse_args()
    if args.kloc is not None and (not isfinite(args.kloc) or args.kloc <= 0):
        parser.error("--kloc must be a finite positive number")

    projects = read_projects()
    # Size is a goal in MOOT, but a proposal's size estimate is a planning input.
    drivers = [name for name in projects if not name.endswith(("X", "+", "-"))]
    numeric = [SIZE] + [name for name in drivers if name[0].isupper()]
    ratings = [name for name in drivers if name[0].islower()]
    size_known = args.kloc is not None
    proposal = pd.DataFrame([{name: np.nan for name in numeric + ratings}])
    if size_known:
        proposal.loc[0, SIZE] = args.kloc
        print(f"Using a proposed size of {args.kloc:g} thousand lines of code.")
    else:
        print("No proposal details were supplied. These provisional estimates assume "
              f"the historical median size of {projects[SIZE].median():g} thousand lines of code.")
    print("The model fills in unspecified project ratings with their most common historical values.")

    effort, effort_error, effort_count = estimate(
        projects, proposal, "Effort-", numeric, ratings, size_known,
    )
    defects, defect_error, defect_count = estimate(
        projects, proposal, "Defects-", numeric, ratings, size_known,
    )
    print(f"Budget about {ceil(effort):,} staff-months as a starting estimate.")
    print(f"QA should plan for about {round(defects):,} defects.")
    print(f"In held-out historical checks, half the effort estimates missed by "
          f"{effort_error:,.0f} staff-months or less ({effort_count} projects).")
    print(f"Half the defect estimates missed by {defect_error:,.0f} defects or less "
          f"({defect_count} projects).")
    print("To translate the defect estimate into a tester count, use your team's "
          "defect-handling capacity and the time available for testing.")
    if not size_known:
        print("When you have a size estimate, rerun with --kloc followed by that estimate.")


if __name__ == "__main__":
    main()
