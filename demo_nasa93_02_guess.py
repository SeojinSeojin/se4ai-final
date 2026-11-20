"""Estimate software effort and defects from the NASA93 project records."""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"


def estimate(projects, target, kloc):
    columns = [target] if kloc is None else [SIZE, target]
    records = projects[columns].dropna()
    if kloc is None:
        # Without a project profile, use the historical median for each outcome.
        features = np.zeros((len(records), 1))
        proposed = [[0.0]]
        model = DummyRegressor(strategy="median")
    else:
        features = np.log1p(records[[SIZE]].to_numpy())
        proposed = [[np.log1p(kloc)]]
        model = TransformedTargetRegressor(
            regressor=LinearRegression(), func=np.log1p, inverse_func=np.expm1
        )

    outcomes = records[target].to_numpy()
    held_out = cross_val_predict(model, features, outcomes, cv=LeaveOneOut())
    error = np.mean(np.abs(held_out.clip(min=0) - outcomes))
    prediction = model.fit(features, outcomes).predict(proposed)[0]
    return max(0, prediction), error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kloc", type=float, help="Estimated size in thousands of lines of code")
    args = parser.parse_args()
    projects = pd.read_csv(DATA, skipinitialspace=True, na_values="?")
    if args.kloc is None:
        print("No project details were supplied. These starting estimates use historical medians.")
    else:
        if not math.isfinite(args.kloc) or args.kloc <= 0:
            parser.error("--kloc must be a positive, finite number")
        smallest, largest = projects[SIZE].min(), projects[SIZE].max()
        print(f"Estimates for a project of {args.kloc:g} thousand lines of code.")
        if not smallest <= args.kloc <= largest:
            print(f"The historical sizes span {smallest:g} to {largest:g} thousand lines.")
            print("This estimate extends beyond the sizes in the data.")

    effort, effort_error = estimate(projects, "Effort-", args.kloc)
    defects, defect_error = estimate(projects, "Defects-", args.kloc)
    print(f"Budget about {math.ceil(effort):,} staff-months.")
    print(f"QA should plan for about {defects:,.0f} defects.")
    print(
        "When each historical project was estimated using the other projects, "
        f"the estimates missed by {effort_error:,.0f} staff-months and "
        f"{defect_error:,.0f} defects on average."
    )
    print("To turn the defect estimate into a tester count, use your team's testing capacity and schedule.")
    if args.kloc is None:
        print("If you have a size estimate, rerun with --kloc followed by the size in thousands of lines.")


if __name__ == "__main__":
    main()
