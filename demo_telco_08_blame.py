"""Compare single-fact churn predictors and report churn by internet service."""

from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
TARGET = "churn"
CONTRACTS = {
    "Month_to_month": "Month-to-month",
    "One_year": "One-year contract",
    "Two_year": "Two-year contract",
}
SERVICES = {"Fiber_optic": "Fiber optic", "DSL": "DSL", "No": "No internet service"}


def score_fact(data, churn, column, folds):
    """Measure how well one customer fact ranks churn risk on held-out rows."""
    model = DecisionTreeClassifier(max_depth=5, min_samples_leaf=40, random_state=42)
    fact = data[[column]]
    if column[0].isupper():
        fact = fact.apply(pd.to_numeric, errors="coerce")
        pipeline = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), model)
    else:
        fact = fact.fillna("?")
        pipeline = make_pipeline(OneHotEncoder(handle_unknown="ignore"), model)
    return cross_val_score(pipeline, fact, churn, cv=folds, scoring="roc_auc").mean()


def show_rates(data, column, labels):
    for value, label in labels.items():
        group = data.loc[data[column].eq(value), TARGET]
        if len(group):
            left = group.eq("Yes").sum()
            print(f"  {label} — {left / len(group):.1%} left ({left:,} of {len(group):,})")


def main():
    data = pd.read_csv(DATA, dtype=str, na_values=["?"], skipinitialspace=True)
    data = data.loc[data[TARGET].isin(["Yes", "No"])]
    churn = data[TARGET].eq("Yes")
    facts = [
        column for column in data
        if column not in (TARGET, "customerID") and not column.endswith("X")
    ]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = {column: score_fact(data, churn, column, folds) for column in facts}
    best = max(scores, key=scores.get)

    print("Which single customer fact best predicts who leaves?")
    label = "Contract type" if best == "contract" else best.rstrip("+-")
    print(f"  {label} was the strongest single predictor in this dataset.")
    print(f"  Using only that fact, the model ranked a customer who left above one")
    print(f"  who stayed about {scores[best]:.0%} of the time in held-out comparisons.")
    if best == "contract":
        show_rates(data, best, CONTRACTS)

    print("\nDoes faster internet service reduce churn?")
    show_rates(data, "internetService", SERVICES)
    rates = churn.groupby(data["internetService"]).mean()
    gap = 100 * (rates["Fiber_optic"] - rates["DSL"])
    direction = "higher" if gap >= 0 else "lower"
    print(f"  Fiber customers had a churn rate {abs(gap):.1f} percentage points {direction} than DSL customers.")
    print("  The data records service type. It does not measure actual speeds or show")
    print("  what would happen to the same customers if they switched to fiber.")


if __name__ == "__main__":
    main()
