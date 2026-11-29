"""Estimate development effort and defects for an example NASA93 proposal."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor, make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from demo_nasa93_01_remember import DEFECTS, EFFORT, SIZE


def load_projects():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    projects = pd.read_csv(path, skipinitialspace=True, na_values="?")
    ratings = [name for name in projects if name[0].islower()
               and not name.endswith(("X", "+", "-"))]
    projects[ratings] = projects[ratings].apply(
        lambda column: column.str.strip().replace("?", np.nan)
    )
    return projects, ratings


def make_estimator(ratings):
    preprocess = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(np.log1p),
                       StandardScaler()), [SIZE]),
        (make_pipeline(SimpleImputer(strategy="most_frequent"),
                       OneHotEncoder(handle_unknown="ignore")), ratings),
    )
    return TransformedTargetRegressor(
        regressor=make_pipeline(preprocess, Ridge(alpha=10, solver="lsqr")),
        func=np.log1p, inverse_func=np.expm1,
    )


def main():
    projects, ratings = load_projects()
    features = [SIZE, *ratings]
    # Historical delivered size stands in for the size estimated at proposal time.
    proposal = pd.DataFrame([{SIZE: 25, **dict.fromkeys(ratings, "n")}])
    model = make_estimator(ratings)
    folds = KFold(n_splits=5, shuffle=True, random_state=42)

    print("Example proposal with 25,000 planned lines of code and nominal project ratings.")
    print("These are planning assumptions because no proposal details were supplied.")
    for target, label, unit in [
        (EFFORT, "Development budget", "staff-months"),
        (DEFECTS, "Expected defects for QA", "defects"),
    ]:
        history = projects.dropna(subset=[target])
        inputs, outcomes = history[features], history[target]
        predictions = cross_val_predict(model, inputs, outcomes, cv=folds)
        typical_miss = np.median(np.abs(predictions - outcomes))
        model.fit(inputs, outcomes)
        estimate = model.predict(proposal)[0]
        print(f"{label} — about {estimate:,.0f} {unit}. "
              f"In historical checks, half the estimates were within "
              f"{typical_miss:,.0f} {unit} of the actual result.")
    print("The historical checks use delivered code size. Estimates for a real "
          "proposal also depend on how accurate its planned size is.")


if __name__ == "__main__":
    main()
