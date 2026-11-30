"""Find the best single churn predictor and compare fiber with DSL."""

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from demo_marketing_01_remember import load_customers
from demo_telco_04_remember_guess import BILL
from demo_telco_05_blame import churn_model
from demo_telco_07_blame import difference, rate

INTERNET = "internetService"


def show_best_fact(features, left):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = {}
    for field in features:
        column = features[[field]].copy()
        if field == "tenure":
            # The MOOT header treats tenure as a category.
            column = column.rename(columns={"tenure": "customerTenure"})
            column["customerTenure"] = column["customerTenure"].astype(object)
        scores[field] = cross_val_score(
            churn_model(column), column, left, cv=folds, scoring="neg_log_loss",
        ).mean()

    best = max(scores, key=scores.get)
    label = {"contract": "contract type", "tenure": "time with the company",
             BILL: "monthly bill", "TotalCharges-": "total charges"}.get(best, best)
    print("1. Which single fact best predicts who leaves?")
    print(f"   The strongest single clue was {label}. We tried each customer detail "
          "on its own and chose the one that gave the most accurate chances of leaving "
          "on customers held out of training.")
    if best == "contract":
        for contract, churn in left.groupby(features[best]).mean().sort_values(ascending=False).items():
            print(f"   - {contract.replace('_', ' ')} customers: {churn:.1%} left.")


def show_internet(features, left):
    print("\n2. Does faster internet reduce churn?")
    observed = left.groupby(features[INTERNET]).agg(["mean", "size"])
    for service, label in [("Fiber_optic", "Fiber"), ("DSL", "DSL"), ("No", "No internet")]:
        print(f"   - {label}: {observed.at[service, 'mean']:.1%} left "
              f"({observed.at[service, 'size']:,} customers).")

    subscribers = features.loc[features[INTERNET].isin(["DSL", "Fiber_optic"])]
    subscribers = subscribers.drop(columns="TotalCharges-")
    model = churn_model(subscribers).fit(subscribers, left.loc[subscribers.index])
    dsl, fiber = [
        rate(model, subscribers, subscribers[BILL], internetService=service)
        for service in ("DSL", "Fiber_optic")
    ]
    print(f"   Comparing the same mix of internet customers at the same monthly bills, "
          f"estimated churn was {fiber:.1f}% for fiber and {dsl:.1f}% for DSL "
          f"({difference(fiber, dsl)} for fiber). The comparison also accounts for "
          "contract type, time with the company and other recorded customer details.")
    print("   Fiber customers left more often in these records. The file records plan "
          "type, so actual speed and the effect of upgrading customers remain unknown.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    left = customers["churn"].eq("Yes")
    features = customers.drop(columns=["churn", "customerID", "csv_line"])
    features = features.loc[:, ~features.columns.str.endswith("X")].copy()
    numeric = [name for name in features if name[0].isupper()]
    features[numeric] = features[numeric].apply(pd.to_numeric, errors="coerce")
    show_best_fact(features, left)
    # The existing adjusted model treats tenure as months.
    features["tenure"] = pd.to_numeric(features["tenure"], errors="coerce")
    show_internet(features, left)


if __name__ == "__main__":
    main()
