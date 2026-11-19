"""Find the best single churn predictor and compare internet plans."""

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from demo_marketing_01_remember import load_customers
from demo_telco_05_blame import churn_model
from demo_telco_07_blame import describe_gap, fitted_model


def best_single_fact(features, left, numeric):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = {}
    for name in features:
        fact = features[[name]]
        model = churn_model(fact, [name] if name in numeric else [])
        scores[name] = cross_val_score(model, fact, left, cv=folds, scoring="neg_log_loss").mean()
    winner = max(scores, key=scores.get)
    print("Which single customer fact best predicts who leaves?")
    print(f"{'Contract type' if winner == 'contract' else winner} gave the most accurate "
          "churn probabilities when we tested each fact on customers held out of training.")
    if winner == "contract":
        rates = left.groupby(features["contract"]).mean()
        for value, label in [("Month_to_month", "Month-to-month"), ("One_year", "One-year"),
                             ("Two_year", "Two-year")]:
            print(f"  {label} contracts: {rates[value]:.1%} left.")


def compare_internet(features, left):
    service = features["internetService"]
    print("\nDoes faster internet reduce churn?")
    for value, label in [("Fiber_optic", "Fiber"), ("DSL", "DSL"), ("No", "No internet")]:
        group = left[service.eq(value)]
        print(f"  {label}: {group.mean():.1%} left ({len(group):,} customers).")

    wired = features.loc[service.isin(["Fiber_optic", "DSL"])]
    profiles = wired.drop(columns=["MonthlyCharges", "TotalCharges"])
    model = fitted_model(profiles, left.loc[profiles.index])
    dsl, fiber = [
        model.predict_proba(profiles.assign(internetService=plan))[:, 1].mean()
        for plan in ("DSL", "Fiber_optic")
    ]
    print(f"For the same mix of DSL and fiber customers, estimated churn went from "
          f"{describe_gap(dsl, fiber)} when comparing DSL with fiber. The comparison "
          "accounts for contract type, time with us, add-ons and other recorded customer "
          "details, while allowing bills to differ by plan.")
    print("Fiber was linked to higher churn in these records. The data identify the "
          "internet plan and cannot establish whether a speed upgrade would change "
          "churn. Plan price and measured speed would need to be separated to answer that.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    features = customers.drop(columns=["customerID", "churn"])
    # Tenure is measured in months despite the lowercase header.
    numeric = [name for name in features if name[0].isupper() or name == "tenure"]
    features[numeric] = features[numeric].apply(pd.to_numeric, errors="coerce")
    left = customers["churn"].eq("Yes")
    best_single_fact(features, left, numeric)
    compare_internet(features, left)


if __name__ == "__main__":
    main()
