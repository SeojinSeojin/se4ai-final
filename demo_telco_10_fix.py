"""Estimate churn differences for two proposed retention offers."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "Month_to_month"
MIN_COMPARISON = 30
MIN_PROPENSITY = 0.05


def load_customers():
    customers = pd.read_csv(DATA, dtype=str, na_values=["?"])
    customers = customers.loc[:, ~customers.columns.str.endswith("X")].copy()
    customers.columns = customers.columns.str.rstrip("+-")
    for name in customers.columns:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name], errors="coerce")
    customers = customers[customers["churn"].isin(["Yes", "No"])].copy()
    months = pd.to_numeric(customers["tenure"], errors="coerce")
    customers["tenureBand"] = pd.cut(
        months,
        bins=[0, 12, 24, np.inf],
        labels=["First year", "Second year", "Over two years"],
        include_lowest=True,
    ).astype(object)
    customers["internetGroup"] = customers["internetService"].map(
        {"DSL": "DSL", "Fiber_optic": "fiber internet", "No": "no internet"}
    )
    return customers


def classifier():
    preprocessing = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         make_column_selector(dtype_include=np.number)),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="Unknown"),
            OneHotEncoder(handle_unknown="ignore"),
        ), make_column_selector(dtype_exclude=np.number)),
    ])
    return make_pipeline(preprocessing, LogisticRegression(max_iter=1000))


def compare(customers, treatment, treated_value):
    """Predict both outcomes for untreated customers with historical overlap."""
    treated = customers[treatment].eq(treated_value)
    churn = customers["churn"].eq("Yes")
    # Recorded charges can already reflect the contract or add-on.
    features = customers.drop(columns=[
        treatment, "customerID", "churn", "MonthlyCharges", "TotalCharges",
        "internetGroup",
    ]).copy()
    features["segment"] = customers["tenureBand"] + " / " + customers["internetGroup"]

    propensity = classifier().fit(features, treated).predict_proba(features)[:, 1]
    overlap = (propensity >= MIN_PROPENSITY) & (propensity <= 1 - MIN_PROPENSITY)
    target = features.loc[~treated & overlap]
    estimates = customers.loc[target.index, ["tenureBand", "internetGroup"]].copy()
    for arm, name in [(False, "current"), (True, "changed")]:
        rows = treated.eq(arm)
        outcome_model = classifier().fit(features.loc[rows], churn.loc[rows])
        estimates[name] = outcome_model.predict_proba(target)[:, 1]
    return estimates


def describe_change(estimates):
    current = 100 * estimates["current"].mean()
    changed = 100 * estimates["changed"].mean()
    difference = current - changed
    direction = "lower" if difference >= 0 else "higher"
    return f"{current:.1f}% to {changed:.1f}% ({abs(difference):.1f} percentage points {direction})"


def report_support(customers):
    eligible = customers[
        customers["contract"].eq(MONTHLY)
        & customers["tenureBand"].eq("First year")
        & customers["internetGroup"].isin(["DSL", "fiber internet"])
        & customers["techSupport"].isin(["No", "Yes"])
    ]
    estimates = compare(eligible, "techSupport", "Yes")
    total = eligible["techSupport"].eq("No").sum()
    print("1. Free tech support for first-year month-to-month customers")
    print(f"   Estimated churn goes from {describe_change(estimates)}.")
    print(f"   The estimate covers {len(estimates):,} of {total:,} first-year customers")
    print("   who have internet and do not already have tech support.")


def report_contract(customers):
    eligible = customers[
        customers["contract"].isin([MONTHLY, "One_year"])
        & customers["tenureBand"].notna()
        & customers["internetGroup"].notna()
    ]
    estimates = compare(eligible, "contract", "One_year")
    groups = ["tenureBand", "internetGroup"]
    history = eligible.groupby(groups + ["contract"]).size().unstack(fill_value=0)
    estimates["drop"] = estimates["current"] - estimates["changed"]
    ranked = []
    thin = []
    for segment, counts in history.iterrows():
        band, internet = segment
        label = f"{band}, {internet}"
        rows = estimates[
            estimates["tenureBand"].eq(band) & estimates["internetGroup"].eq(internet)
        ]
        if min(len(rows), counts["One_year"]) < MIN_COMPARISON:
            thin.append(label)
            continue
        ranked.append((rows["drop"].mean(), label, rows, counts[MONTHLY]))

    print("\n2. Discount to move month-to-month customers onto one-year contracts")
    print("   Estimated churn among customers who switch, ranked by largest drop")
    for _, label, rows, total in sorted(ranked, key=lambda entry: -entry[0]):
        print(f"   {label}: {describe_change(rows)} ({len(rows):,} of {total:,} monthly customers covered)")
    if thin:
        print("   Too little comparable history to rank " + "; ".join(thin) + ".")
    print("   The records do not show how many customers would accept a discount")
    print("   or whether the discount itself would affect churn.")


def main():
    customers = load_customers()
    report_support(customers)
    report_contract(customers)
    print("\nThese estimates compare similar customers in historical records, holding")
    print("recorded customer and service characteristics fixed. Customers chose")
    print("their plans, and unrecorded differences may explain some of the gaps.")
    print("Use a small randomized offer to measure the actual drop and take-up.")


if __name__ == "__main__":
    main()
