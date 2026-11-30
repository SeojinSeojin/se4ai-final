"""Rank single-fact churn predictors and compare fiber with DSL."""

from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
LABELS = {
    "contract": "contract term",
    "tenure": "time as a customer",
    "TotalCharges-": "total charges to date",
    "MonthlyCharges-": "monthly charges",
    "internetService": "internet plan",
}


def rank_facts(customers):
    churn = customers["churn"].eq("Yes")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = {}
    for name in customers:
        if name in {"churn", "customerID"} or name.endswith("X"):
            continue

        # Each model gets exactly one customer fact. Fit preprocessing in each fold.
        if name[0].isupper():
            fact = customers[[name]].apply(pd.to_numeric, errors="coerce")
            model = make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                DecisionTreeClassifier(max_depth=3, min_samples_leaf=40, random_state=42),
            )
        else:
            fact = customers[[name]].fillna("(missing)")
            model = make_pipeline(
                OneHotEncoder(handle_unknown="ignore"),
                LogisticRegression(max_iter=1000),
            )
        scores[name] = cross_val_score(model, fact, churn, cv=cv, scoring="roc_auc").mean()

    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def compare_internet(customers):
    plans = {"Fiber_optic": "Fiber", "DSL": "DSL", "No": "No internet"}
    print("\nDoes faster internet reduce churn?")
    for code, label in plans.items():
        group = customers.loc[customers["internetService"].eq(code), "churn"]
        left = group.eq("Yes")
        print(f"  {label}: {left.mean():.1%} left ({left.sum():,} of {len(left):,}).")

    # Give both plans the same mix of contract terms and customer tenure.
    # Weight each shared group by how much overlap it has between plans.
    subscribers = customers[customers["internetService"].isin(["Fiber_optic", "DSL"])]
    subscribers = subscribers.dropna(subset=["contract", "tenure"])
    groups = (
        subscribers.assign(left=subscribers["churn"].eq("Yes"))
        .groupby(["contract", "tenure", "internetService"])["left"]
        .agg(["mean", "size"])
        .unstack("internetService")
        .dropna()
    )
    counts = groups["size"]
    weights = counts["Fiber_optic"] * counts["DSL"] / counts.sum(axis=1)
    rates = groups["mean"].mul(weights, axis=0).sum() / weights.sum()
    difference = 100 * (rates["Fiber_optic"] - rates["DSL"])
    print(
        "  Among customers on comparable contract terms and with the same time "
        f"as a customer, churn was {rates['Fiber_optic']:.1%} for fiber and "
        f"{rates['DSL']:.1%} for DSL ({difference:+.1f} percentage points for fiber)."
    )
    print(
        "  Fiber customers were more likely to leave in these records. "
        "The data records plan type, and other customer differences could explain "
        "the gap. It cannot tell us whether upgrading a customer would change "
        "their likelihood of leaving."
    )


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers[customers["churn"].isin(["Yes", "No"])]
    (best, score), (second, second_score), *_ = rank_facts(customers)
    print("Which single customer fact best predicts who leaves?")
    print(f"  {LABELS.get(best, best).capitalize()} came out on top.")
    print(
        f"  In held-out data, it ranked a customer who left above one who stayed "
        f"{score:.1%} of the time, counting ties as half. "
        f"The runner-up was {LABELS.get(second, second)} ({second_score:.1%})."
    )
    if best == "contract":
        for term, group in customers.groupby("contract"):
            print(f"  {term.replace('_', ' ').capitalize()}: {group['churn'].eq('Yes').mean():.1%} left.")
    compare_internet(customers)


if __name__ == "__main__":
    main()
