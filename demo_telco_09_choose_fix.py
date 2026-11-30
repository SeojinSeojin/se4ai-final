"""Compare two retention offers using observed telecom customer records."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PRICE = "MonthlyCharges-"
GROUP_NAMES = {
    "gender": {"Female": "women", "Male": "men"},
    "SeniorCitizen": {0: "non-seniors", 1: "senior citizens"},
    "partner": {"No": "customers without a partner", "Yes": "customers with a partner"},
    "dependents": {
        "No": "customers without dependents",
        "Yes": "customers with dependents",
    },
}


def make_model(columns):
    numeric = [column for column in columns if column[0].isupper()]
    symbolic = [column for column in columns if column[0].islower()]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    return make_pipeline(preprocess, LogisticRegression(max_iter=2000))


def estimate_risks(features, churn):
    discount = features.assign(**{PRICE: features[PRICE] * 0.90})
    extra_line = features.assign(multipleLines="Yes")
    scenarios = (features, discount, extra_line)
    risks = np.empty((len(scenarios), len(features)))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for train, test in folds.split(features, churn):
        model = make_model(features.columns)
        model.fit(features.iloc[train], churn.iloc[train])
        for index, scenario in enumerate(scenarios):
            risks[index, test] = model.predict_proba(scenario.iloc[test])[:, 1]
    return risks


def report_discount(features, baseline, discounted):
    # Rank by the total expected reduction, accounting for both group size and risk.
    gains = baseline - discounted
    candidates = []
    for column, groups in GROUP_NAMES.items():
        for value, label in groups.items():
            eligible = (features[column] == value) & features[PRICE].notna()
            if eligible.any():
                candidates.append((gains[eligible].sum(), label, eligible))

    saved, label, eligible = max(candidates, key=lambda candidate: candidate[0])
    cost = features.loc[eligible, PRICE].sum() * 0.10
    print("1. Who should receive the 10% monthly discount?")
    if saved > 0:
        print(f"   Offer it to {label} if choosing on modeled churn reduction.")
    else:
        print(f"   Hold off. The strongest candidate was {label}, with no modeled reduction.")
    print(f"   For {eligible.sum():,} customers like those in this group, modeled churn "
          f"moves from {baseline[eligible].mean():.1%} to {discounted[eligible].mean():.1%}.")
    print(f"   Estimated churn cases avoided across the group: {saved:+.1f}. "
          f"Discount cost: ${cost:,.0f} per month at the starting customer count.")
    print("   The comparison maximizes total churn cases avoided across the groups "
          "defined by gender, senior status, partner status, or dependents.")


def report_extra_line(features, baseline, with_line, churn):
    seniors = features["SeniorCitizen"] == 1
    eligible = seniors & (features["phoneService"] == "Yes") & (
        features["multipleLines"] == "No"
    )
    before = baseline[eligible].mean()
    after = with_line[eligible].mean()
    change = (after - before) * 100
    overall_change = (with_line[eligible] - baseline[eligible]).sum() / seniors.sum() * 100
    print()
    print("2. What would a free additional line do for senior customers?")
    print(f"   Among {eligible.sum():,} seniors who already have one line, "
          f"observed churn was {churn[eligible].mean():.1%}.")
    print(f"   With full uptake at the same monthly bill, modeled churn moves from "
          f"{before:.1%} to {after:.1%} ({change:+.2f} percentage points).")
    print(f"   Across all {seniors.sum():,} seniors, the modeled change is "
          f"{overall_change:+.2f} percentage points.")


def main():
    data = pd.read_csv(DATA, na_values="?")
    data = data.loc[data["churn"].isin(["Yes", "No"])]
    churn = data["churn"].eq("Yes")
    # TotalCharges summarizes past bills and tenure. Keep it out of the offer model.
    features = data.drop(columns=["customerID", "TotalCharges-", "churn"])
    features = features.loc[:, ~features.columns.str.endswith("X")]
    baseline, discounted, with_line = estimate_risks(features, churn)
    report_discount(features, baseline, discounted)
    report_extra_line(features, baseline, with_line, churn)
    print()
    print("Both scenarios use historical associations and assume other customer "
          "details stay fixed. The records cannot establish how customers would "
          "respond to either offer. A randomized pilot can measure the actual effect.")


if __name__ == "__main__":
    main()
