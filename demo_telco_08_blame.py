"""Find the strongest single churn predictor and compare internet plans."""

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from demo_marketing_01_remember import load_customers
from demo_telco_05_blame import fit_churn
from demo_telco_07_blame import CONTROLS, average_churn


INTERNET = "internetService"
PLAN_LABELS = {"Fiber_optic": "Fiber", "DSL": "DSL", "No": "No internet"}


def report_best_fact(features, left):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = {}
    for column in features:
        values = features[[column]]
        if column[0].isupper():
            values = values.apply(pd.to_numeric, errors="coerce")
            prepare = SimpleImputer(strategy="median")
        else:
            values = values.astype("string").fillna("(missing)").astype(str)
            prepare = OneHotEncoder(handle_unknown="ignore")
        model = make_pipeline(
            prepare, DecisionTreeClassifier(max_depth=3, min_samples_leaf=0.02,
                                            random_state=42)
        )
        scores[column] = cross_val_score(model, values, left, cv=folds,
                                         scoring="roc_auc").mean()

    best = max(scores, key=scores.get)
    label = {"contract": "Contract term"}.get(best, best)
    print("Which single customer fact tells us the most about churn?")
    print(f"  {label} was the strongest predictor when we tested each account detail "
          "on its own on held-out customers.")
    print(f"  It ranked a customer who left above one who stayed about {scores[best]:.0%} "
          "of the time, counting ties as half.")
    if best == "contract":
        for term, rate in left.groupby(features[best]).mean().items():
            print(f"    {term.replace('_', ' ').capitalize()} churn was {rate:.1%}.")


def report_internet(features, left):
    print("\nDoes faster internet reduce churn?")
    for plan, rate in left.groupby(features[INTERNET]).mean().items():
        print(f"  {PLAN_LABELS[plan]} customers had {rate:.1%} recorded churn.")

    # Compare fiber with DSL among internet subscribers, keeping the account
    # mix fixed. Price and add-ons can be part of what changes with the plan.
    controls = ["tenure" if column == "Tenure" else column for column in CONTROLS]
    plans = features.loc[features[INTERNET].isin(["DSL", "Fiber_optic"]),
                         [INTERNET, *controls]].dropna()
    model = fit_churn(plans, left.loc[plans.index])
    fiber, dsl = [
        average_churn(model, plans.assign(**{INTERNET: plan}))
        for plan in ("Fiber_optic", "DSL")
    ]
    print(f"  For the same mix of contract terms, time as a customer, billing choices "
          f"and demographics, estimated churn was {fiber:.1%} for fiber and "
          f"{dsl:.1%} for DSL across {len(plans):,} internet accounts.")
    comparison = "higher" if fiber > dsl else "lower" if fiber < dsl else "the same"
    print(f"  After adjustment, estimated churn for fiber was {comparison} compared with DSL.")
    print("  These records compare service types as sold. They cannot tell us "
          "whether increasing speed by itself would change churn.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers.churn.isin(["Yes", "No"])]
    left = customers.churn.eq("Yes")
    features = customers.drop(columns=["customerID", "churn"])
    features = features.loc[:, ~features.columns.str.endswith("X")]
    with threadpool_limits(limits=1):
        report_best_fact(features, left)
        report_internet(features, left)


if __name__ == "__main__":
    main()
