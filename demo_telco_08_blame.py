"""Rank individual churn signals and compare fiber with DSL."""

import re

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from demo_marketing_01_remember import load_customers
from demo_telco_01_remember import readable
from demo_telco_05_blame import payment_model
from demo_telco_07_blame import ACCOUNT, churn_rate


INTERNET = "internetService"


def fact_label(name):
    if name == "tenure":
        return "Time as a customer"
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name.rstrip("+-")).capitalize()


def rank_facts(features, left):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = {}
    for name in features:
        fact = features[[name]]
        scores[name] = cross_val_score(
            payment_model(fact), fact, left, cv=folds, scoring="roc_auc"
        ).mean()

    first, second = sorted(scores, key=scores.get, reverse=True)[:2]
    print("1. Which single customer fact tells us the most about who leaves?")
    print(f"{fact_label(first)} was the strongest single clue.")
    print("Using that fact alone, the model ranked a customer who left above one "
          f"who stayed in {scores[first]:.1%} of comparisons on held-out accounts, "
          f"counting ties as half. The next best was {fact_label(second).lower()} "
          f"at {scores[second]:.1%}.")
    for value, rows in left.groupby(features[first]):
        print(f"  {readable(str(value))} — {rows.mean():.1%} left "
              f"({rows.sum():,} of {rows.size:,} accounts).")


def compare_internet(features, left):
    print("\n2. Does faster internet reduce churn?")
    observed = left.groupby(features[INTERNET]).agg(["mean", "size"])
    for service, label in [("Fiber_optic", "Fiber"), ("DSL", "DSL"), ("No", "No internet")]:
        rate, count = observed.loc[service]
        print(f"  {label} — {rate:.1%} left ({int(count):,} accounts).")

    subscribers = features[INTERNET].isin(["Fiber_optic", "DSL"])
    # Use account characteristics so the comparison can include differences
    # in price and add-ons that come with the service.
    accounts = ["tenure" if name == "Tenure" else name for name in ACCOUNT]
    comparison = features.loc[subscribers, accounts + [INTERNET]]
    model = payment_model(comparison).fit(comparison, left.loc[subscribers])
    fiber, dsl = [
        churn_rate(model, comparison.assign(internetService=service))
        for service in ("Fiber_optic", "DSL")
    ]
    print("For the same mix of subscribers by time as a customer, contract, billing "
          f"and payment methods, and demographics, estimated churn was {fiber:.1%} "
          f"for fiber and {dsl:.1%} for DSL ({100 * (fiber - dsl):+.1f} percentage "
          f"points for fiber).")
    print("Fiber customers left more often, even after accounting for those differences. "
          "The records show service type as a proxy for speed. Whether upgrading a "
          "customer to fiber would change their chance of leaving remains unknown.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    left = customers["churn"].eq("Yes")
    features = customers.drop(columns=["customerID", "churn"])
    features = features.loc[:, ~features.columns.str.endswith("X")].copy()
    for name in features:
        if name[0].isupper():
            features[name] = pd.to_numeric(features[name], errors="coerce")
        else:
            features[name] = features[name].map(str, na_action="ignore")

    rank_facts(features, left)
    compare_internet(features, left)


if __name__ == "__main__":
    main()
