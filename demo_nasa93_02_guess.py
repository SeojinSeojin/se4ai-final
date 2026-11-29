"""Estimate software effort and defects for a proposed project."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from demo_nasa93_01_remember import DATA, DRIVERS


def main():
    projects = pd.read_csv(DATA, skipinitialspace=True, na_values="?")
    size = "Kloc+"
    targets = ["Effort-", "Defects-"]
    ratings = list(DRIVERS)
    historical = projects.dropna(subset=[size, *targets])
    features = historical[[size, *ratings]]
    # Historical delivered size serves as the proxy for estimated size at proposal time.
    planned_size = features[size].median()
    proposal = pd.DataFrame([{size: planned_size, **{field: "n" for field in ratings}}])

    preprocessing = ColumnTransformer([
        ("size", "passthrough", [size]),
        ("ratings", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), ratings),
    ])
    model = make_pipeline(
        preprocessing, RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42)
    )
    predictions = cross_val_predict(
        model, features, historical[targets], cv=GroupKFold(n_splits=5),
        groups=historical["idX"],
    )
    effort_error, defect_error = mean_absolute_error(
        historical[targets], predictions, multioutput="raw_values"
    )
    model.fit(features, historical[targets])
    effort, defects = model.predict(proposal)[0]

    print(f"Planning example using {len(historical)} NASA93 records. No proposal details were supplied.")
    print(f"Assumed size is {planned_size:,.1f} thousand lines of code "
          "(the historical median), with nominal ratings for all project factors.")
    print(f"Budget about {effort:,.0f} staff-months as a starting estimate.")
    print(f"QA should plan for about {defects:,.0f} defects.")
    print(f"On held-out historical projects, the estimates missed by an average of "
          f"{effort_error:,.0f} staff-months and {defect_error:,.0f} defects.")
    print("The historical check uses delivered size. Errors may be larger when planned size is uncertain.")
    print("To turn the defect estimate into a tester count, use your team's expected "
          "defects handled per tester over the planned test period.")


if __name__ == "__main__":
    main()
