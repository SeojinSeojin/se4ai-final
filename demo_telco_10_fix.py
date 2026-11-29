"""Estimate churn differences for two retention offers from historical accounts."""

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "Month_to_month"
ONE_YEAR = "One_year"
MIN_GROUP_SIZE = 20
TENURE_LABELS = ["First year", "13–24 months", "25+ months"]
INTERNET_LABELS = {"DSL": "DSL", "Fiber_optic": "Fiber", "No": "No internet"}
FEATURES = ["segment", "gender", "SeniorCitizen", "partner", "dependents", "phoneService"]


def read_customers():
    customers = pd.read_csv(DATA, na_values="?")
    # Tenure is a duration in months despite its lowercase MOOT header.
    tenure = pd.to_numeric(customers["tenure"], errors="coerce")
    customers["tenure_group"] = pd.cut(
        tenure, [-1, 12, 24, float("inf")], labels=TENURE_LABELS
    )
    customers["segment"] = (
        customers["tenure_group"].astype("string")
        + ", "
        + customers["internetService"].map(INTERNET_LABELS)
    )
    return customers.loc[customers["churn"].isin(["Yes", "No"])].dropna(
        subset=["segment"]
    )


def estimate_risks(current, alternative):
    """Average both fitted churn probabilities over the same current customers."""
    current_features = current[FEATURES].fillna("Missing").astype(str)
    predictions = pd.DataFrame(index=current.index)
    # Fit each group separately so churn patterns can differ between the groups.
    # Exclude charges and billing choices, which may change with the offer.
    for label, group in (("current", current), ("alternative", alternative)):
        model = make_pipeline(
            OneHotEncoder(handle_unknown="ignore"),
            LogisticRegression(max_iter=1000),
        )
        model.fit(group[FEATURES].fillna("Missing").astype(str), group["churn"].eq("Yes"))
        predictions[label] = model.predict_proba(current_features)[:, 1]
    return predictions


def report_support(customers):
    print("1. Free tech support for first-year month-to-month customers")
    first_year = customers.loc[customers["tenure_group"].eq("First year")]
    eligible = first_year["internetService"].isin(["DSL", "Fiber_optic"])
    without_support = first_year.loc[eligible & first_year["techSupport"].eq("No")]
    with_support = first_year.loc[eligible & first_year["techSupport"].eq("Yes")]
    risks = estimate_risks(without_support, with_support).mean()
    drop = risks["current"] - risks["alternative"]
    print(
        f"   For the {len(without_support):,} accounts with internet and without tech support, "
        f"estimated churn goes from {risks['current']:.1%} to {risks['alternative']:.1%}."
    )
    print(f"   That's a {drop * 100:.1f} percentage-point drop if all eligible accounts add support.")
    print(
        f"   Spread across all {len(first_year):,} first-year monthly accounts, including those "
        f"already supported or without internet, that's {drop * len(without_support) / len(first_year) * 100:.1f} percentage points."
    )
    print(f"   The comparison uses {len(with_support):,} similar-tenure monthly accounts with support.")


def report_contracts(monthly, one_year):
    print("\n2. Discount to switch from month-to-month to a one-year contract")
    risks = estimate_risks(monthly, one_year)
    risks["segment"] = monthly["segment"]
    results = risks.groupby("segment").agg(
        monthly_accounts=("current", "size"),
        current=("current", "mean"),
        alternative=("alternative", "mean"),
    )
    results["one_year_accounts"] = one_year["segment"].value_counts().reindex(
        results.index, fill_value=0
    )
    results["drop"] = results["current"] - results["alternative"]
    supported = results[["monthly_accounts", "one_year_accounts"]].min(axis=1).ge(MIN_GROUP_SIZE)
    print("   Ranked by estimated churn reduction among customers who switch.")
    for segment, row in results.loc[supported].sort_values("drop", ascending=False).iterrows():
        print(
            f"   {segment}: {row['current']:.1%} to {row['alternative']:.1%}, "
            f"{row['drop'] * 100:+.1f} points of reduction "
            f"({row['monthly_accounts']:,.0f} monthly and "
            f"{row['one_year_accounts']:,.0f} one-year accounts)."
        )
    for segment, row in results.loc[~supported].iterrows():
        print(
            f"   {segment} has too few accounts for ranking "
            f"({row['monthly_accounts']:,.0f} monthly and {row['one_year_accounts']:,.0f} "
            f"one-year accounts, minimum {MIN_GROUP_SIZE} in each group)."
        )
    print("   The data does not show how many customers would accept a given discount.")


def main():
    customers = read_customers()
    monthly = customers.loc[customers["contract"].eq(MONTHLY)]
    report_support(monthly)
    report_contracts(monthly, customers.loc[customers["contract"].eq(ONE_YEAR)])
    print(
        "\nThese estimates compare historical customers after adjusting for tenure, internet "
        "and phone service, and household and demographic details. Customers chose their "
        "services and contracts, so unmeasured differences may explain some of the gaps. "
        "The data does not establish a churn forecast period or measure the impact of either offer."
    )


if __name__ == "__main__":
    main()
