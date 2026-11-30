"""Estimate development effort and defect workload for a proposed project."""

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import median_absolute_error
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from demo_nasa93_01_remember import DATA, DEFECTS, DRIVERS, EFFORT


def effort_defect_model():
    return make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        TransformedTargetRegressor(regressor=Ridge(alpha=10), func=np.log1p, inverse_func=np.expm1),
    )


def main():
    projects = pd.read_csv(DATA, skipinitialspace=True, na_values="?")
    # Use proposal-time ratings and exclude delivered code size and other outcomes.
    features = list(DRIVERS)
    targets = [EFFORT, DEFECTS]
    history = projects.dropna(subset=targets)
    ratings, outcomes = history[features], history[targets]
    proposal = ratings.mode().iloc[[0]]

    model = effort_defect_model()
    predictions = cross_val_predict(
        model, ratings, outcomes, groups=history["idX"], cv=GroupKFold(n_splits=5)
    )
    effort_error, defect_error = median_absolute_error(outcomes, predictions, multioutput="raw_values")
    model.fit(ratings, outcomes)
    effort, defects = model.predict(proposal)[0]

    print("Preliminary planning estimate for the proposed software project")
    print("No proposal details were supplied. Each project rating uses its most common historical value.")
    print(f"  Development budget — start with about {effort:,.0f} staff-months.")
    print(f"  QA workload — plan for about {defects:,.0f} defects.")
    print(f"Across {len(history)} historical records tested on projects held out of training,")
    print(f"the median miss was {effort_error:,.0f} staff-months for effort and {defect_error:,.0f} defects for QA.")
    print("Tester headcount also depends on how many defects each tester can handle and how much time QA has.")


if __name__ == "__main__":
    main()
