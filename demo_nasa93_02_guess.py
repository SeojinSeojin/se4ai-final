"""Estimate staffing effort and defects from proposal-stage project ratings."""

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT


def proposal_drivers(projects):
    return [name for name in projects if not name.endswith(("+", "-", "X"))]


def make_estimator(drivers):
    numeric = [name for name in drivers if name[0].isupper()]
    symbolic = [name for name in drivers if name[0].islower()]
    preprocess = make_column_transformer(
        (SimpleImputer(strategy="median"), numeric),
        (make_pipeline(SimpleImputer(strategy="most_frequent"),
                       OneHotEncoder(handle_unknown="ignore")), symbolic),
    )
    return make_pipeline(
        preprocess, RandomForestRegressor(min_samples_leaf=3, random_state=42)
    )


def main():
    projects = pd.read_csv(DATA, skipinitialspace=True, na_values="?")
    projects.index += 2  # The header is on CSV line 1.
    targets = [EFFORT, DEFECTS]
    drivers = proposal_drivers(projects)
    train, test = train_test_split(
        projects.dropna(subset=targets), test_size=0.25, random_state=42
    )
    profile = test[drivers].iloc[[0]]
    print("No proposal ratings were supplied, so these estimates assume the")
    print(f"new project has the same ratings as the project on CSV line {profile.index[0]}.")
    print("The estimates use project ratings such as complexity and team capability.")

    for target, label, unit in [
        (EFFORT, "Budget about", "staff-months"),
        (DEFECTS, "Plan QA work for about", "defects"),
    ]:
        model = make_estimator(drivers)
        model.fit(train[drivers], train[target])
        predictions = model.predict(test[drivers])
        error = mean_absolute_error(test[target], predictions)
        print(f"\n{label} {predictions[0]:,.0f} {unit} for this example.")
        print(f"Across {len(test)} projects held back from training, estimates")
        print(f"were off by {error:,.0f} {unit} on average.")

    print("\nTo turn the defect estimate into a tester count, use your team's")
    print("defect-handling capacity over the planned test window.")


if __name__ == "__main__":
    main()
