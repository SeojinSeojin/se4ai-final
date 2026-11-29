"""Rank individual churn predictors and compare observed churn by internet service."""

from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
CONTRACT_LABELS = {
    "Month_to_month": "Month-to-month",
    "One_year": "One-year",
    "Two_year": "Two-year",
}


def single_fact_scores(customers, churn):
    """Use the same held-out customers to evaluate each one-column model."""
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = {}
    for name in customers:
        if name in {"customerID", "churn"} or name.endswith(("X", "+", "-")):
            continue
        values = customers[[name]]
        if name[0].isupper():
            values = values.apply(pd.to_numeric, errors="raise")
            encoder = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
            )
        else:
            encoder = make_pipeline(
                SimpleImputer(strategy="constant", fill_value="(missing)"),
                OneHotEncoder(handle_unknown="ignore"),
            )
        model = make_pipeline(encoder, LogisticRegression())
        scores[name] = cross_val_score(
            model, values, churn, cv=folds, scoring="roc_auc"
        ).mean()
    return sorted(scores, key=scores.get, reverse=True), scores


def print_rates(churn, groups, labels):
    rates = churn.groupby(groups, observed=True).agg(["mean", "size"])
    for value, label in labels.items():
        rate, count = rates.loc[value, ["mean", "size"]]
        print(f"  {label} — {rate:.1%} left ({count:,.0f} customers)")
    return rates["mean"]


def main():
    customers = pd.read_csv(DATA, dtype=str, na_values=["?"], keep_default_na=False)
    customers = customers.dropna(subset=["churn"])
    churn = customers["churn"].map({"Yes": 1, "No": 0})
    ranked, scores = single_fact_scores(customers, churn)
    winner = ranked[0]
    names = {"contract": "contract type", "tenure": "how long they have been a customer"}

    print("Which single customer fact best predicts churn?")
    print(f"  The strongest clue was {names.get(winner, winner)}.")
    print(
        f"  Using only that fact, the model ranked a customer who left above one "
        f"who stayed about {scores[winner]:.0%} of the time on held-out data "
        "(50% is chance, with ties given half credit)."
    )
    if winner == "contract":
        print_rates(churn, customers["contract"], CONTRACT_LABELS)
    elif winner == "tenure":
        tenure = pd.to_numeric(customers["tenure"])
        bands = pd.cut(tenure, [-1, 6, 24, float("inf")], labels=["0–6", "7–24", "25+"])
        print_rates(churn, bands, {band: f"{band} months" for band in bands.cat.categories})
    print(
        "  Each model used one field. Customer IDs and the two charge fields "
        "marked as business objectives were excluded."
    )

    print("\nDoes faster internet reduce churn?")
    rates = print_rates(
        churn,
        customers["internetService"],
        {"Fiber_optic": "Fiber", "DSL": "DSL", "No": "No internet service"},
    )
    difference = (rates["Fiber_optic"] - rates["DSL"]) * 100
    print(f"  Fiber customers left {difference:.1f} percentage points more often than DSL customers.")
    print("  The data records service type rather than measured speed. Customers")
    print("  chose or were offered different plans, so these rates cannot tell us")
    print("  whether upgrading a DSL customer to fiber would change their chance of leaving.")


if __name__ == "__main__":
    main()
