"""Compare two retention offers using out-of-fold churn scenarios."""

from pathlib import Path

import os

# Keep the OpenMP model fit efficient on this small customer table.
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY_BILL = "MonthlyCharges-"
DISCOUNT = 0.10
DEMOGRAPHICS = {
    "gender": {"Female": "Women", "Male": "Men"},
    "SeniorCitizen": {0: "Non-seniors", 1: "Senior citizens"},
    "partner": {"Yes": "Customers with a partner", "No": "Customers without a partner"},
    "dependents": {
        "Yes": "Customers with dependents",
        "No": "Customers without dependents",
    },
}


def read_customers():
    data = pd.read_csv(DATA, na_values="?", skipinitialspace=True)
    data = data.dropna(subset=["churn"]).reset_index(drop=True)
    for column in data:
        if column[0].isupper() and not column.endswith("X"):
            data[column] = pd.to_numeric(data[column], errors="coerce")
    return data


def predict_scenarios(features, churn, scenarios):
    # Age status is a binary flag. Tenure is a duration despite its lowercase header.
    numeric = [MONTHLY_BILL, "tenure"]
    categorical = features.columns.difference(numeric).tolist()
    preprocessing = ColumnTransformer(
        [
            ("numeric", "passthrough", numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             categorical),
        ]
    )
    model = make_pipeline(
        preprocessing,
        HistGradientBoostingClassifier(
            max_iter=150, max_leaf_nodes=15, min_samples_leaf=40,
            l2_regularization=2, random_state=42,
        ),
    )
    predictions = {name: np.empty(len(features)) for name in scenarios}
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for train, test in folds.split(features, churn):
        model.fit(features.iloc[train], churn.iloc[train])
        for name, scenario in scenarios.items():
            predictions[name][test] = model.predict_proba(scenario.iloc[test])[:, 1]
    return predictions


def report_discount(data, baseline, discounted):
    rows = []
    for column, groups in DEMOGRAPHICS.items():
        for value, label in groups.items():
            members = data[column].eq(value) & data[MONTHLY_BILL].gt(0)
            if not members.any():
                continue
            cost = DISCOUNT * data.loc[members, MONTHLY_BILL].sum()
            avoided = (baseline[members] - discounted[members]).sum()
            rows.append((1_000 * avoided / cost, label, members.sum(), avoided, cost,
                         baseline[members].mean(), discounted[members].mean()))

    rows.sort(reverse=True)
    score, label, count, avoided, cost, before, after = rows[0]
    print("1. Who should get the 10% monthly discount?")
    print("   With no fixed spending cap or customer lifetime values supplied,")
    print("   I ranked groups by modeled cancellations avoided per $1,000 of monthly discounts.")
    print("   Each row is a separate offer to one group. Groups can overlap.")
    for efficiency, name, size, _, _, _, _ in rows:
        print(f"   {name:31} {size:5,d} customers  {efficiency:+6.2f} per $1,000")
    if score > 0:
        print(f"   First group to test: {label.lower()}.")
    else:
        print(f"   Hold off on a rollout. The highest-ranked group was {label.lower()},")
        print("   and even that group showed no modeled reduction in churn.")
    print(f"   For {count:,} customers in that group, predicted churn goes from "
          f"{before:.1%} to {after:.1%}.")
    print(f"   That's {avoided:+.1f} modeled cancellations avoided over the dataset's")
    print(f"   churn window and ${cost:,.0f} in discounts for one month at full enrollment.")


def report_free_line(seniors, eligible, baseline, free_line):
    print("\n2. What would a free second phone line do for senior citizens?")
    before = baseline[eligible].mean()
    after = free_line[eligible].mean()
    change = 100 * (after - before)
    print(f"   For the {eligible.sum():,} seniors with exactly one phone line,")
    print(f"   predicted churn goes from {before:.1%} to {after:.1%} "
          f"({change:+.1f} percentage points).")
    print("   This assumes everyone eligible takes the line and their monthly bill stays the same.")
    print("   Seniors without phone service or with multiple lines are outside the offer.")
    senior_before = baseline[seniors].mean()
    senior_after = free_line[seniors].mean()
    print(f"   Across all {seniors.sum():,} seniors, predicted churn goes from "
          f"{senior_before:.1%} to {senior_after:.1%} "
          f"({100 * (senior_after - senior_before):+.1f} percentage points).")


def main():
    data = read_customers()
    churn = data["churn"].eq("Yes")
    # Omit the account identifier and cumulative charges, a function of billing history.
    features = data.drop(columns=["customerID", "TotalCharges-", "churn"])
    features = features.loc[:, ~features.columns.str.endswith("X")]

    discounted = features.copy()
    discounted[MONTHLY_BILL] *= 1 - DISCOUNT
    seniors = data["SeniorCitizen"].eq(1)
    eligible = (
        seniors
        & data["phoneService"].eq("Yes")
        & data["multipleLines"].eq("No")
    )
    free_line = features.copy()
    free_line.loc[eligible, "multipleLines"] = "Yes"

    predictions = predict_scenarios(
        features, churn, {"current": features, "discount": discounted, "line": free_line}
    )
    baseline = predictions["current"]
    report_discount(data, baseline, predictions["discount"])
    report_free_line(seniors, eligible, baseline, predictions["line"])
    print(f"\nThe model's held-out churn ranking score (ROC AUC) is "
          f"{roc_auc_score(churn, baseline):.2f}.")
    print("These estimates come from historical differences in bills and phone plans.")
    print("The data contains no record of who received either offer, so the actual")
    print("effect remains unknown. Randomly assign each offer and compare churn")
    print("with a group that keeps its current terms before committing to a rollout.")


if __name__ == "__main__":
    main()
