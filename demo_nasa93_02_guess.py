"""Estimate staff-months and defects from a proposed project's profile."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from demo_nasa93_01_remember import BUGS, DATA, EFFORT, SIZE


def load_projects():
    projects = pd.read_csv(DATA, na_values="?", skipinitialspace=True)
    ratings = [
        name for name in projects
        if name[0].islower() and not name.endswith(("X", "+", "-"))
    ]
    projects[ratings] = projects[ratings].apply(
        lambda column: column.str.strip().replace("?", pd.NA).fillna("unknown")
    )
    inputs = [SIZE, *ratings]
    return projects, inputs


def make_estimator(inputs):
    return make_pipeline(
        ColumnTransformer([
            ("size", SimpleImputer(strategy="median"), [SIZE]),
            ("ratings", OneHotEncoder(handle_unknown="ignore"), inputs[1:]),
        ]),
        RandomForestRegressor(random_state=42),
    )


def main():
    projects, inputs = load_projects()
    train, test = train_test_split(
        projects.dropna(subset=[EFFORT, BUGS]), test_size=0.25, random_state=42
    )
    model = make_estimator(inputs)
    # Fit separately so the scale of one outcome cannot dominate the other.
    example = test.dropna(subset=[SIZE]).iloc[[0]]
    print(f"Example proposal assuming {example[SIZE].iloc[0]:g} thousand lines of code")
    print(f"and the planning ratings from historical CSV line {example.index[0] + 2}.")
    print("Use your proposal's expected size and ratings for a project-specific estimate.")
    for target, label, unit in [
        (EFFORT, "Starting budget", "staff-months"),
        (BUGS, "Expected QA workload", "defects"),
    ]:
        model.fit(train[inputs], train[target])
        estimate = model.predict(example[inputs])[0]
        error = mean_absolute_error(test[target], model.predict(test[inputs]))
        print(f"{label} — about {estimate:,.0f} {unit}. "
              f"Estimates were off by {error:,.0f} {unit} on average "
              f"across {len(test)} held-out projects.")


if __name__ == "__main__":
    main()
