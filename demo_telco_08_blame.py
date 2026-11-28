"""Compare single-fact churn predictions and observed churn by internet plan."""

from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
SERVICE_NAMES = {"DSL": "DSL", "Fiber_optic": "Fiber", "No": "No internet"}
CONTRACT_NAMES = {
    "Month_to_month": "Month-to-month",
    "One_year": "One-year",
    "Two_year": "Two-year",
}
FACT_NAMES = {"contract": "contract term"}


def single_fact_scores(customers, churn):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    def prediction_loss(model, features):
        return -cross_val_score(
            model, features, churn, cv=folds, scoring="neg_log_loss"
        ).mean()

    constant = pd.DataFrame({"constant": 0}, index=customers.index)
    baseline = prediction_loss(DummyClassifier(strategy="prior"), constant)
    scores = {}
    for column in customers:
        # This file has an unmarked ID and an unmarked outcome. Score
        # all other customer facts except columns explicitly marked X.
        if column in {"customerID", "churn"} or column.endswith("X"):
            continue
        features = customers[[column]]
        if column[0].isupper():
            features = features.apply(pd.to_numeric, errors="raise")
        if column[0].isupper() and features[column].nunique() > 10:
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                KBinsDiscretizer(n_bins=10, strategy="quantile"),
                LogisticRegression(),
            )
        else:
            model = make_pipeline(
                OneHotEncoder(handle_unknown="ignore"),
                LogisticRegression(),
            )
        scores[column] = 1 - prediction_loss(model, features) / baseline
    return pd.Series(scores).sort_values(ascending=False)


def churn_summary(data, group, names):
    for value, label in names.items():
        outcomes = data.loc[data[group].eq(value), "churned"]
        if len(outcomes):
            print(f"  {label}: {outcomes.mean():.1%} ({outcomes.sum():,} of {len(outcomes):,})")


def main():
    customers = pd.read_csv(DATA, dtype=str, na_values="?").dropna(subset=["churn"])
    churn = customers["churn"].map({"No": 0, "Yes": 1})
    scores = single_fact_scores(customers, churn)
    best = scores.index[0]
    print(f"1. The strongest single clue is {FACT_NAMES.get(best, best)}.")
    print(
        f"   Using this fact cut prediction error by {scores.iloc[0]:.1%} compared with "
        "using the overall churn rate."
    )
    print("   We scored probability forecasts on customers held out of training.")
    data = customers.assign(churned=churn)
    if best == "contract":
        print("   Observed churn by contract term")
        churn_summary(data, "contract", CONTRACT_NAMES)

    print("\n2. Fiber customers left more often than DSL customers in this dataset.")
    print("   Observed churn by internet service")
    churn_summary(data, "internetService", SERVICE_NAMES)
    rates = data.groupby(["contract", "internetService"])["churned"].mean().unstack()
    print("   Comparing customers on the same contract term")
    for value, label in CONTRACT_NAMES.items():
        print(f"  {label}: {rates.loc[value, 'Fiber_optic']:.1%} fiber vs. "
              f"{rates.loc[value, 'DSL']:.1%} DSL")
    print("   The data records service type. It cannot tell us whether increasing a")
    print("   customer's speed would change their likelihood of leaving.")


if __name__ == "__main__":
    main()
