"""Estimate software effort and defects from proposal-stage ratings."""

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline

from demo_nasa93_01_remember import RATINGS, load_customers


def main():
    projects = load_customers("nasa93dem.csv")
    fields = [name for name in projects if not name.endswith(("+", "-", "X"))]
    levels = {code: level for level, code in enumerate(RATINGS)}
    ratings = projects[fields].apply(lambda column: column.str.strip().map(levels))
    # Use an actual historical combination of ratings as the example proposal.
    profile = pd.DataFrame([ratings.value_counts().idxmax()], columns=fields)
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(min_samples_leaf=5, random_state=42),
    )
    folds = KFold(n_splits=5, shuffle=True, random_state=42)

    print("No proposal details were supplied, so these estimates assume the most")
    print("common combination of project ratings in the historical data.")
    print("The estimates use proposal-stage ratings and assume no specific code size.")
    for target, question, unit in [
        ("Effort-", "How much effort should I budget?", "staff-months"),
        ("Defects-", "How many defects should QA plan for?", "defects"),
    ]:
        known = projects[target].notna()
        inputs, outcomes = ratings.loc[known], projects.loc[known, target]
        error = -cross_val_score(
            model, inputs, outcomes, cv=folds, scoring="neg_mean_absolute_error"
        ).mean()
        estimate = model.fit(inputs, outcomes).predict(profile)[0]
        print(f"\n{question} About {estimate:,.0f} {unit}.")
        print(f"Historical predictions were off by {error:,.0f} {unit} on average "
              "when tested on projects held out of training.")

    print("\nUse these as rough planning figures. The historical errors are large.")
    print("To turn the defect estimate into a tester count, QA also needs")
    print("its expected testing throughput and the time available.")


if __name__ == "__main__":
    main()
