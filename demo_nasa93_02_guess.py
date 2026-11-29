"""Estimate staffing effort and defects for a proposed NASA software project."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
TARGETS = ["Effort-", "Defects-"]
SIZE = "Kloc+"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kloc", type=float, help="Estimated thousands of lines of code")
    args = parser.parse_args()

    projects = pd.read_csv(DATA, dtype=str)
    projects = projects.apply(lambda column: column.str.strip()).replace("?", np.nan)
    # Size is supplied as a planning estimate even though MOOT marks it as a goal.
    predictors = [
        name for name in projects if name == SIZE or not name.endswith(("+", "-", "X"))
    ]
    numeric = [name for name in predictors if name[0].isupper()]
    symbolic = [name for name in predictors if not name[0].isupper()]
    projects[numeric + TARGETS] = projects[numeric + TARGETS].apply(pd.to_numeric)
    features = projects[predictors]
    typical_size = features[SIZE].median()
    size = typical_size if args.kloc is None else args.kloc
    if not np.isfinite(size) or size <= 0:
        parser.error("--kloc must be a finite positive number")

    # Missing proposal details use historical medians and modes from the model.
    proposal = pd.DataFrame(np.nan, index=[0], columns=predictors)
    proposal[symbolic] = proposal[symbolic].astype(object)
    proposal.loc[0, SIZE] = size

    preprocessing = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    model = make_pipeline(
        preprocessing,
        RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=42),
    )

    if args.kloc is None:
        print(f"Planning assumption: {size:,.1f} thousand lines of code "
              "(the historical median).")
    else:
        print(f"Planning assumption: {size:,.1f} thousand lines of code.")
    print("Other project details use the most common historical ratings.")
    if size < features[SIZE].min() or size > features[SIZE].max():
        print("The proposed size is outside the historical range, where this model "
              "cannot reliably estimate how effort or defects change with size.")
    print()

    for target, label, unit in [
        ("Effort-", "Budget", "staff-months"),
        ("Defects-", "QA should plan for", "defects"),
    ]:
        observed = projects[target].notna()
        x, y = features.loc[observed], projects.loc[observed, target]
        folds = KFold(n_splits=5, shuffle=True, random_state=42)
        historical_predictions = cross_val_predict(model, x, y, cv=folds)
        error = np.abs(y.to_numpy() - historical_predictions).mean()
        estimate = model.fit(x, y).predict(proposal)[0]
        print(f"{label} about {estimate:,.0f} {unit}.")
        print(f"  Across {len(y)} historical projects, forecasts were off by "
              f"{error:,.0f} {unit} on average when tested on held-out projects.")
    print()
    print("To turn the defect estimate into a tester count, use your team's "
          "defect-handling capacity per tester over the planned QA period.")


if __name__ == "__main__":
    main()
