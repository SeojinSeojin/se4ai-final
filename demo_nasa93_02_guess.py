"""Estimate software effort and defects from a planned code size."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"


def estimate(projects, target, planned_kloc):
    history = projects[[SIZE, target]].dropna()
    history = history[(history[SIZE] > 0) & (history[target] >= 0)]

    # Fit on a log scale because effort and defects span several orders of magnitude.
    sizes = np.log(history[[SIZE]].to_numpy())
    outcomes = history[target].to_numpy()
    model = LinearRegression()
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    held_out = np.expm1(cross_val_predict(model, sizes, np.log1p(outcomes), cv=folds))
    median_error = np.median(np.abs(outcomes - held_out.clip(min=0)))

    model.fit(sizes, np.log1p(outcomes))
    prediction = np.expm1(model.predict([[np.log(planned_kloc)]])[0])
    return max(0, prediction), median_error, len(history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kloc", type=float, help="Planned size in thousands of lines of code")
    args = parser.parse_args()
    if args.kloc is not None and (not np.isfinite(args.kloc) or args.kloc <= 0):
        parser.error("--kloc must be a finite positive number")

    columns = [SIZE, "Effort-", "Defects-"]
    projects = pd.read_csv(DATA, usecols=columns, skipinitialspace=True, na_values="?")
    projects = projects.apply(pd.to_numeric, errors="coerce")
    historical_sizes = projects.loc[projects[SIZE] > 0, SIZE]
    planned_kloc = args.kloc if args.kloc is not None else historical_sizes.median()

    if args.kloc is None:
        print(f"No project size supplied. Assuming {planned_kloc * 1000:,.0f} lines of code, "
              "the median size in the NASA project records.")
    else:
        print(f"Planned size is {planned_kloc * 1000:,.0f} lines of code.")
        if not historical_sizes.min() <= planned_kloc <= historical_sizes.max():
            print("This size falls outside the historical data, so the estimates are extrapolations.")

    effort, effort_error, effort_count = estimate(projects, "Effort-", planned_kloc)
    defects, defect_error, defect_count = estimate(projects, "Defects-", planned_kloc)
    print(f"Budget about {effort:,.0f} staff-months of development effort.")
    print(f"QA should plan for about {defects:,.0f} defects.")
    print(f"In held-out checks on historical projects, the median miss was "
          f"{effort_error:,.0f} staff-months across {effort_count} projects and "
          f"{defect_error:,.0f} defects across {defect_count} projects.")
    print("To turn the defect forecast into a tester headcount, use your test window "
          "and the number of defects each tester can handle in that time.")


if __name__ == "__main__":
    main()
