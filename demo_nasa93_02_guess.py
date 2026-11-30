"""Estimate software effort and defects from planning-stage project ratings."""

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from demo_nasa93_01_remember import OUTCOMES, load_customers


def planning_ratings(projects):
    features = [
        name for name in projects
        if name != "csv_line" and not name.endswith(("+", "-", "X"))
    ]
    numeric = [name for name in features if name[0].isupper()]
    ratings = projects[features].copy()
    for name in features:
        values = ratings[name].astype("string").str.strip().replace("?", None)
        ratings[name] = pd.to_numeric(values) if name in numeric else (
            values.astype(object).where(values.notna(), float("nan"))
        )

    return ratings


def effort_defect_model(ratings):
    numeric = [name for name in ratings if name[0].isupper()]
    symbolic = [name for name in ratings if name not in numeric]
    prepare = make_column_transformer(
        (SimpleImputer(strategy="median"), numeric),
        (make_pipeline(SimpleImputer(strategy="most_frequent"),
                       OneHotEncoder(handle_unknown="ignore")), symbolic),
    )
    return make_pipeline(
        prepare, RandomForestRegressor(min_samples_leaf=4, random_state=42)
    )


def main():
    projects = load_customers("nasa93dem.csv")
    ratings = planning_ratings(projects)
    # Use a typical rating in each field when no proposal ratings are provided.
    proposal = ratings.mode().iloc[[0]].copy()
    for name in ratings:
        if name[0].isupper():
            proposal[name] = ratings[name].median()

    model = effort_defect_model(ratings)
    checks = KFold(n_splits=5, shuffle=True, random_state=42)

    print("Planning estimates for a typical NASA93 project")
    print("No proposal details were supplied. These estimates assume typical historical")
    print("project ratings and use planning ratings only. Delivered code size is excluded.")
    for target, answer in [
        ("Effort-", "Use about {estimate:,.0f} staff-months as the starting budget."),
        ("Defects-", "For QA staffing, use about {estimate:,.0f} defects as a planning estimate."),
    ]:
        known = projects[target].notna()
        inputs, outcomes = ratings.loc[known], projects.loc[known, target]
        error = -cross_val_score(
            model, inputs, outcomes, cv=checks, scoring="neg_mean_absolute_error"
        ).mean()
        model.fit(inputs, outcomes)
        estimate = model.predict(proposal)[0]
        print(f"\n{answer.format(estimate=estimate)}")
        print(f"On held-out past projects, estimates missed by {error:,.0f} "
              f"{OUTCOMES[target].lower()} on average.")

    print("\nUse the defect estimate with your team's testing capacity to set headcount.")


if __name__ == "__main__":
    main()
