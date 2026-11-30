"""Rank single-customer clues and compare observed churn by internet service."""

from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
FIELD_LABELS = {"contract": "contract type", "tenure": "time with the company"}
SERVICE_LABELS = {"Fiber_optic": "Fiber", "DSL": "DSL", "No": "No internet service"}


def single_fact_model(field):
    if field[0].isupper():
        # Allow different churn rates across ranges, with cutoffs learned per fold.
        encoder = KBinsDiscretizer(n_bins=8, strategy="uniform", subsample=None)
        imputer = SimpleImputer(strategy="median", add_indicator=True)
    else:
        encoder = OneHotEncoder(handle_unknown="ignore")
        imputer = SimpleImputer(strategy="constant", fill_value="Missing")
    return make_pipeline(imputer, encoder, LogisticRegression(max_iter=1000))


def report_best_fact(customers, churn):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = "neg_log_loss"
    baseline = -cross_val_score(
        DummyClassifier(strategy="prior"), customers[["contract"]], churn,
        cv=cv, scoring=scoring,
    ).mean()

    losses = {}
    for field in customers:
        if field in {"customerID", "churn"} or field.endswith("X"):
            continue
        values = customers[[field]]
        if field[0].isupper():
            values = values.apply(pd.to_numeric, errors="coerce")
        losses[field] = -cross_val_score(
            single_fact_model(field), values, churn, cv=cv, scoring=scoring,
        ).mean()

    best = min(losses, key=losses.get)
    improvement = 1 - losses[best] / baseline
    print(f"1. The strongest single clue was {FIELD_LABELS.get(best, best)}.")
    print(
        f"   It reduced churn probability prediction error by {improvement:.0%} "
        "compared with giving everyone the same risk estimate."
    )
    print("   Each fact was tested on customers held out from model training.")
    rates = churn.groupby(customers[best]).agg(["mean", "size"])
    if len(rates) <= 6:
        for value, row in rates.sort_values("mean", ascending=False).iterrows():
            print(f"   {str(value).replace('_', ' ').capitalize()}: "
                  f"{row['mean']:.1%} left ({row['size']:,.0f} customers).")


def report_internet(customers, churn):
    service = customers["internetService"]
    rates = churn.groupby(service).agg(["mean", "size"])
    fiber_gap = rates.loc["Fiber_optic", "mean"] - rates.loc["DSL", "mean"]
    direction = "higher" if fiber_gap > 0 else "lower"
    print("\n2. Does faster internet reduce churn?")
    print("   This dataset records service type. We used fiber as a proxy for faster service.")
    for plan, label in SERVICE_LABELS.items():
        row = rates.loc[plan]
        print(f"   {label}: {row['mean']:.1%} left ({row['size']:,.0f} customers).")
    if fiber_gap == 0:
        print("   Fiber and DSL customers left at the same rate.")
    else:
        print(f"   Fiber churn was {abs(fiber_gap) * 100:.1f} percentage points "
              f"{direction} than DSL churn.")
    print("   Comparing fiber and DSL customers with the same contract type:")
    internet_rates = churn[service.isin(["Fiber_optic", "DSL"])].groupby(
        [customers["contract"], service]
    ).mean().unstack()
    for contract, row in internet_rates.iterrows():
        print(f"   {contract.replace('_', ' ').capitalize()}: "
              f"{row['Fiber_optic']:.1%} fiber vs. {row['DSL']:.1%} DSL.")
    print("   Customers chose different plans and may differ in other ways. "
          "These records cannot tell us whether upgrading a customer would change their risk of leaving.")


def main():
    customers = pd.read_csv(DATA, dtype=str, na_values=["?"])
    churn = customers["churn"].map({"Yes": 1, "No": 0}).dropna().astype(int)
    customers = customers.loc[churn.index]
    report_best_fact(customers, churn)
    report_internet(customers, churn)


if __name__ == "__main__":
    main()
