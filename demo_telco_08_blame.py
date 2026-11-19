"""Compare single-fact churn predictions and observed internet churn rates."""

from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def best_customer_fact(customers, left):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = {}
    for name in customers:
        # customerID is a row identifier even though its header has no X suffix.
        if name == "customerID" or name.endswith(("+", "-", "X")):
            continue
        feature = customers[[name]].copy()
        if name[0].isupper():
            feature[name] = pd.to_numeric(feature[name], errors="coerce")
            encoding = make_pipeline(
                SimpleImputer(strategy="median"),
                KBinsDiscretizer(n_bins=5, strategy="uniform", subsample=None),
            )
        else:
            feature[name] = feature[name].fillna("Missing")
            encoding = OneHotEncoder(handle_unknown="ignore")
        model = make_pipeline(encoding, LogisticRegression())
        scores[name] = cross_val_score(
            model, feature, left, cv=folds, scoring="neg_log_loss"
        ).mean()
    return max(scores, key=scores.get)


def main():
    customers = pd.read_csv(DATA, dtype=str, na_values=["?"])
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    left = customers["churn"].eq("Yes")

    best = best_customer_fact(customers.drop(columns="churn"), left)
    label = "contract type" if best == "contract" else best
    print(f"1. The strongest single clue that a customer will leave is {label}.")
    print("   It gave the most accurate churn probabilities on held-out customers")
    print("   when each customer fact was tested on its own.")
    rates = left.groupby(customers[best]).agg(["sum", "count", "mean"])
    for value, rate in rates.sort_values("mean", ascending=False).iterrows():
        print(f"   {value.replace('_', '-').capitalize()}: "
              f"{rate['mean']:.1%} left ({rate['sum']:,.0f} of {rate['count']:,.0f}).")

    print()
    print("2. Does faster internet reduce churn? These records don't establish that.")
    print("   Using service type as a proxy for speed, fiber customers left more")
    print("   often than DSL customers:")
    rates = left.groupby(customers["internetService"]).agg(["sum", "count", "mean"])
    for value, label in [("Fiber_optic", "Fiber"), ("DSL", "DSL"), ("No", "No internet")]:
        rate = rates.loc[value]
        print(f"   {label}: {rate['mean']:.1%} left "
              f"({rate['sum']:,.0f} of {rate['count']:,.0f}).")

    by_contract = left.groupby([customers["contract"], customers["internetService"]])
    comparison = by_contract.mean().unstack().dropna(subset=["Fiber_optic", "DSL"])
    if not comparison.empty and comparison["Fiber_optic"].gt(comparison["DSL"]).all():
        print("   Fiber also had higher churn than DSL within each contract type.")
    print("   Customers on these plans can differ in other ways, so these figures")
    print("   cannot tell us whether upgrading a customer to fiber would keep them.")


if __name__ == "__main__":
    main()
