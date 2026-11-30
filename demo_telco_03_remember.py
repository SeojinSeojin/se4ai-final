"""Describe observed churn and find a low-priority promotion segment."""

from pathlib import Path

import pandas as pd
from scipy.stats import binomtest
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY_CHARGE = "MonthlyCharges-"


def compare_phone_lines(customers):
    phone = customers.loc[customers["phoneService"].eq("Yes")]
    one = phone.loc[phone["multipleLines"].eq("No"), "left"]
    multiple = phone.loc[phone["multipleLines"].eq("Yes"), "left"]
    difference = multiple.mean() - one.mean()
    print("1. Are customers with more phone lines less likely to switch?")
    print(f"   One line: {one.mean():.1%} left ({one.sum():,} of {len(one):,}).")
    print(
        f"   Multiple lines: {multiple.mean():.1%} left "
        f"({multiple.sum():,} of {len(multiple):,})."
    )
    answer = "Yes" if difference < 0 else "No"
    direction = "lower" if difference < 0 else "higher"
    print(
        f"   {answer}. The observed rate was {abs(difference) * 100:.1f} "
        f"percentage points {direction} for multiple lines."
    )
    print("   This comparison covers phone customers and does not establish cause.")


def find_low_priority_segment(customers):
    eligible = customers.dropna(subset=[MONTHLY_CHARGE, "contract", "internetService"])
    train, holdout = train_test_split(
        eligible, test_size=0.35, random_state=42, stratify=eligible["left"]
    )
    cutoff = train[MONTHLY_CHARGE].quantile(0.25)
    low_train = train.loc[train[MONTHLY_CHARGE].le(cutoff)]
    low_holdout = holdout.loc[holdout[MONTHLY_CHARGE].le(cutoff)]

    # A shallow tree keeps the promotion rule easy to describe and apply.
    features = ["contract", "internetService"]
    training_features = pd.get_dummies(low_train[features])
    model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=75, random_state=42)
    model.fit(training_features, low_train["left"])

    profiles = low_train.groupby(features).size().reset_index(name="count")
    profile_features = pd.get_dummies(profiles[features]).reindex(
        columns=training_features.columns, fill_value=False
    )
    profiles["risk"] = model.predict_proba(profile_features)[:, 1]
    best = profiles.sort_values(["risk", "count"], ascending=[True, False]).iloc[0]
    segment = low_holdout.loc[
        low_holdout["contract"].eq(best["contract"])
        & low_holdout["internetService"].eq(best["internetService"]),
        "left",
    ]

    contract = best["contract"].replace("_", "-").lower()
    internet = (
        "no internet service"
        if best["internetService"] == "No"
        else f'{best["internetService"]} internet service'
    )
    print("\n2. Which low-paying customers are lowest priority for promotions?")
    print(
        f"   Customers paying at most ${cutoff:.2f} a month, "
        f"with a {contract} contract and {internet}."
    )
    print("   The price cutoff is the bottom quarter of monthly charges in the training data.")
    if segment.empty:
        print("   The separate evaluation sample had no customers in this group.")
        return

    departures = int(segment.sum())
    interval = binomtest(departures, len(segment)).proportion_ci(method="exact")
    print(
        f"   In a separate evaluation sample, {departures:,} of {len(segment):,} left "
        f"({segment.mean():.1%}, with a 95% interval of {interval.low:.1%}–"
        f"{interval.high:.1%}). Among all low-paying customers in that sample, "
        f"{low_holdout['left'].mean():.1%} left."
    )


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers[MONTHLY_CHARGE] = pd.to_numeric(customers[MONTHLY_CHARGE], errors="coerce")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["left"] = customers["churn"].eq("Yes")
    compare_phone_lines(customers)
    find_low_priority_segment(customers)


if __name__ == "__main__":
    main()
