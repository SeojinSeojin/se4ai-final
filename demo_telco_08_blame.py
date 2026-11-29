"""Find the strongest standalone churn clue and compare internet services."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_score

from demo_marketing_02_guess import RESPONSE
from demo_marketing_04_flow import fit_coupon_model
from demo_telco_03_remember import PROFILE
from demo_telco_07_blame import fit_model


INTERNET = "internetService"
SERVICE_NAMES = {"DSL": "DSL", "Fiber_optic": "Fiber", "No": "No internet service"}


def strongest_clue(customers, left):
    fields = customers.drop(columns=["customerID", "churn"])
    fields = fields.loc[:, ~fields.columns.str.endswith("X")]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    losses = {}
    for name, values in fields.items():
        if name[0].isupper():
            features = pd.to_numeric(values, errors="coerce").to_frame()
        else:
            features = pd.get_dummies(values, prefix=name, dummy_na=True, dtype=float)
        model = fit_coupon_model(features.assign(**{RESPONSE: left}), list(features))
        losses[name] = -cross_val_score(
            model, features, left, cv=folds, scoring="neg_log_loss"
        ).mean()

    best = min(losses, key=losses.get)
    baseline_loss = log_loss(left, [left.mean()] * len(left))
    print("1. Which single customer fact best predicts churn?")
    print(f"{PROFILE.get(best, best)} gave the most accurate churn probabilities "
          "when we tested one customer detail at a time on accounts held out of training.")
    print(f"It reduced prediction error by {1 - losses[best] / baseline_loss:.0%} "
          "compared with giving every customer the overall churn rate.")
    if best == "contract":
        for contract, rate in left.groupby(customers[best]).mean().items():
            print(f"  {contract.replace('_', ' ').capitalize()} — {rate:.1%} left")


def compare_internet(customers, left):
    print("\n2. Does faster internet reduce churn?")
    for service, label in SERVICE_NAMES.items():
        outcomes = left.loc[customers[INTERNET].eq(service)]
        print(f"  {label} — {outcomes.mean():.1%} left ({outcomes.sum():,} of {len(outcomes):,})")

    internet = customers.loc[customers[INTERNET].isin(["DSL", "Fiber_optic"])]
    services = [field for field in PROFILE if field != INTERNET]
    bundle = internet.groupby(services, dropna=False).ngroup()
    overlap = internet[INTERNET].groupby(bundle).transform("nunique").eq(2)
    internet = internet.loc[overlap]
    fiber = internet[INTERNET].eq("Fiber_optic").astype(float)
    model, features = fit_model(internet, bundle.loc[overlap].astype(str), fiber.to_frame())
    dsl_rate, fiber_rate = [
        model.predict_proba(features.assign(**{INTERNET: option}))[:, 1].mean()
        for option in (0.0, 1.0)
    ]
    print(f"Among {len(internet):,} customers in contract and service groups that had "
          "both DSL and fiber, estimated churn after accounting for other recorded "
          f"details such as tenure was {dsl_rate:.1%} with DSL and {fiber_rate:.1%} with fiber.")
    print("The comparison includes any price differences between plans. The file "
          "records service type and churn. It gives no measured speeds or evidence "
          "that upgrading a customer would prevent them from leaving.")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    customers = pd.read_csv(path, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    left = customers["churn"].eq("Yes")
    strongest_clue(customers, left)
    compare_internet(customers, left)


if __name__ == "__main__":
    main()
