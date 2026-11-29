"""Estimate software effort and defects from NASA93 project records."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"


def main():
    projects = pd.read_csv(DATA, dtype=str).apply(lambda column: column.str.strip())
    projects = projects.replace("?", np.nan)
    inputs = [name for name in projects if not name.endswith(("+", "-", "X"))]
    numeric = [name for name in projects if name[0].isupper()]
    projects[numeric] = projects[numeric].apply(pd.to_numeric)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project", action="append", default=[], metavar="COLUMN=VALUE",
        help="Supply a known project rating. Repeat for each known rating.",
    )
    args = parser.parse_args()
    ratings = {}
    for item in args.project:
        name, separator, value = item.partition("=")
        if not separator or name not in inputs:
            parser.error(f"expected COLUMN=VALUE with one of: {', '.join(inputs)}")
        value = value.strip()
        if value == "?":
            continue
        if name in numeric:
            try:
                value = float(value)
            except ValueError:
                parser.error(f"{name} requires a numeric value")
            if not np.isfinite(value):
                parser.error(f"{name} requires a finite value")
        elif value not in projects[name].dropna().unique():
            parser.error(f"unknown rating for {name}: {value!r}")
        ratings[name] = value

    if ratings:
        print("Planning estimates based on the supplied ratings and NASA93 projects.")
    else:
        print("No project ratings were supplied. These starting estimates use the "
              "median of the historical NASA93 projects for each outcome.")

    for target, label, unit in (
        ("Effort-", "Staffing budget", "staff-months"),
        ("Defects-", "QA should plan for", "defects"),
    ):
        history = projects.dropna(subset=[target])
        if ratings:
            columns = list(ratings)
            numeric_ratings = [name for name in columns if name in numeric]
            symbolic_ratings = [name for name in columns if name not in numeric]
            prepare = ColumnTransformer([
                ("numeric", SimpleImputer(strategy="median"), numeric_ratings),
                ("symbolic", OneHotEncoder(handle_unknown="ignore"), symbolic_ratings),
            ])
            model = make_pipeline(
                prepare, RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                               criterion="absolute_error", random_state=42),
            )
            model.fit(history[columns], history[target])
            estimate = model.predict(pd.DataFrame([ratings]))[0]
        else:
            baseline = np.zeros((len(history), 1))
            model = DummyRegressor(strategy="median").fit(baseline, history[target])
            estimate = model.predict([[0]])[0]
        print(f"{label}: about {estimate:,.0f} {unit}.")

    print("To turn the defect estimate into a tester headcount, use your team's "
          "defect-handling capacity over the planned QA period.")


if __name__ == "__main__":
    main()
