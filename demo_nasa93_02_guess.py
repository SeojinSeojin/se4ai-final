"""Estimate software effort and reported defects from planned code size."""

import argparse

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.model_selection import KFold, cross_val_score

from demo_nasa93_01_remember import NASA_DATA, OUTCOMES, load_customers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kloc", type=float, help="planned size in thousands of lines of code")
    args = parser.parse_args()
    if args.kloc is not None and (not np.isfinite(args.kloc) or args.kloc <= 0):
        parser.error("--kloc must be a finite positive number")

    projects = load_customers(NASA_DATA)[OUTCOMES].apply(pd.to_numeric, errors="coerce")
    projects = projects.loc[projects["Kloc"].gt(0)]
    size = projects["Kloc"].median() if args.kloc is None else args.kloc
    if args.kloc is None:
        print(f"Planning example assuming {size:g} thousand lines of code, the historical median.")
    else:
        print(f"Planning estimate for {size:g} thousand lines of code.")
    print("Estimates use planned size alone and assume projects like those in NASA's history.")
    if not projects["Kloc"].min() <= size <= projects["Kloc"].max():
        print("The planned size falls outside the historical size range.")

    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    for target, question, unit in [
        ("Effort", "How much effort should I budget?", "staff-months"),
        ("Defects", "How many defects should QA expect?", "reported defects"),
    ]:
        known = projects.dropna(subset=[target])
        sizes = np.log(known[["Kloc"]].to_numpy())
        outcomes = known[target]
        # A log link with log size fits a positive power-law mean for each outcome.
        model = PoissonRegressor(alpha=0, max_iter=1000)
        estimate = model.fit(sizes, outcomes).predict(np.log([[size]]))[0]
        baseline = DummyRegressor(strategy="mean")
        error, baseline_error = (
            -cross_val_score(estimator, sizes, outcomes, cv=folds,
                             scoring="neg_mean_absolute_error").mean()
            for estimator in (model, baseline)
        )
        print(f"\n{question}")
        print(f"  About {estimate:,.0f} {unit}.")
        print(f"  Across {len(known)} past projects held out in turn, estimates missed by "
              f"{error:,.0f} {unit} on average.")
        print(f"  Using the historical average for every project missed by "
              f"{baseline_error:,.0f} {unit} on average.")

    print("\nTo turn the defect estimate into a tester count, use your team's "
          "testing capacity and the time available.")


if __name__ == "__main__":
    main()
