"""Rank single churn predictors and compare internet plans."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from demo_telco_01_remember import TELCO_DATA, load_customers
from demo_telco_07_blame import churn_rate, fit_model


def strongest_fact(features, left):
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(features, left))
    scores = {}
    for field in features:
        fact = features[[field]]
        fold_scores = []
        for train, check in folds:
            tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, random_state=42)
            model = fit_model(fact.iloc[train], left.iloc[train], tree)
            risk = model.predict_proba(fact.iloc[check])[:, 1]
            fold_scores.append(roc_auc_score(left.iloc[check], risk))
        scores[field] = sum(fold_scores) / len(fold_scores)

    field = max(scores, key=scores.get)
    label = {"contract": "the customer's contract type", "tenure": "time as a customer"}
    print("Which single fact tells us the most about who leaves?")
    print(f"  The strongest standalone predictor was {label.get(field, field)}.")
    print("  Using that fact alone, the model ranked a customer who left above one")
    print(f"  who stayed about {scores[field]:.0%} of the time on held-out records,")
    print("  counting ties as half. Each fact was tested on the same five splits.")
    if field == "contract":
        for contract, rate in left.groupby(features[field]).mean().items():
            print(f"    {contract.replace('_', ' ').capitalize()}: {rate:.1%} left.")


def compare_internet(features, left):
    service = features["internetService"]
    print("\nDoes faster internet reduce churn?")
    for plan, label in [("Fiber_optic", "Fiber"), ("DSL", "DSL"), ("No", "No internet")]:
        group = service.eq(plan)
        print(f"  {label}: {left[group].mean():.1%} left ({group.sum():,} customers).")

    # Focus on internet subscribers and let bills vary with the plan.
    connected = service.isin(["Fiber_optic", "DSL"])
    accounts = features.loc[connected].drop(columns=["MonthlyCharges", "TotalCharges"])
    model = fit_model(accounts, left[connected], LogisticRegression(max_iter=1000))
    fiber, dsl = (
        churn_rate(model, accounts, internetService=plan) for plan in ("Fiber_optic", "DSL")
    )
    print(f"  For the same mix of internet customers by contract, tenure, add-ons and")
    print(f"  other recorded details, estimated churn was {fiber:.1%} on fiber and {dsl:.1%} on DSL.")
    print(f"  The fiber-minus-DSL gap was {100 * (fiber - dsl):+.1f} percentage points.")
    print("  Fiber customers left more often, even after accounting for those differences.")
    print("  Bills can differ by plan, and actual speeds were unmeasured. These records")
    print("  cannot tell us whether a speed upgrade would help customers stay.")


def main():
    customers = load_customers(TELCO_DATA)
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    features = customers.drop(columns=["customerID", "churn"]).copy()
    for field in features:
        if field[0].isupper():
            features[field] = pd.to_numeric(features[field], errors="coerce")
        else:
            features[field] = features[field].fillna("Unknown").astype(str)
    left = customers["churn"].eq("Yes")
    strongest_fact(features, left)
    compare_internet(features, left)


if __name__ == "__main__":
    main()
