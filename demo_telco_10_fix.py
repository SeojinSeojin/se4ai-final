"""Estimate churn under two retention scenarios using the Telco snapshot."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "Month_to_month"
ANNUAL = "One_year"
SERVICE_LABELS = {"DSL": "DSL", "Fiber_optic": "Fiber optic", "No": "No internet"}
TENURE_BANDS = [(0, 12), (13, 24), (25, 48), (49, np.inf)]
MIN_COMPARISON = 30

# Use customer and service characteristics shared by the two scenarios.
# Exclude billing amounts and payment choices, which may reflect the current plan.
FEATURES = ["tenure", "log_tenure", "SeniorCitizen", "partner", "dependents",
            "phoneService", "multipleLines"]


def load_customers():
    customers = pd.read_csv(DATA, na_values=["?"])
    columns = {}
    for name in customers.columns:
        if name.endswith("X"):
            continue
        values = customers[name]
        if name[0].isupper():
            values = pd.to_numeric(values, errors="coerce")
        columns[name.rstrip("+-")] = values
    customers = pd.DataFrame(columns)
    # MOOT marks tenure as symbolic. Interpret it as months for eligibility.
    customers["tenure"] = pd.to_numeric(customers["tenure"], errors="coerce")
    customers["log_tenure"] = np.log1p(customers["tenure"])
    return customers.loc[customers["churn"].isin(["Yes", "No"])].copy()


def predict_churn(observed, recipients):
    numeric = [name for name in FEATURES if pd.api.types.is_numeric_dtype(observed[name])]
    symbolic = [name for name in FEATURES if name not in numeric]
    preprocessing = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                   OneHotEncoder(handle_unknown="ignore")), symbolic),
    ])
    model = make_pipeline(preprocessing, LogisticRegression(max_iter=1000))
    model.fit(observed[FEATURES], observed["churn"].eq("Yes"))
    return model.predict_proba(recipients[FEATURES])[:, 1]


def report_support(customers):
    first_year = customers.loc[
        customers["contract"].eq(MONTHLY) & customers["tenure"].between(0, 12)
    ]
    eligible = first_year.loc[
        first_year["internetService"].isin(["DSL", "Fiber_optic"])
        & first_year["techSupport"].eq("No")
    ]
    with_support = first_year.loc[first_year["techSupport"].eq("Yes")]

    # Fit by internet service so that DSL and fiber can have different effects.
    before, after = [], []
    for service, recipients in eligible.groupby("internetService"):
        comparison = with_support.loc[with_support["internetService"].eq(service)]
        before.extend(predict_churn(recipients, recipients))
        after.extend(predict_churn(comparison, recipients))

    avoided = np.sum(before) - np.sum(after)
    print("1. Free tech support in the first year")
    print(f"   Among {len(eligible):,} month-to-month internet customers with up to 12 months")
    print(f"   of service and no tech support, estimated churn goes from {np.mean(before):.1%}")
    print(f"   to {np.mean(after):.1%} if everyone eligible gets and uses the add-on.")
    print(f"   That is {avoided / len(eligible) * 100:+.1f} percentage points of churn reduction")
    print(f"   among recipients and {avoided / len(first_year) * 100:+.1f} points across all")
    print(f"   {len(first_year):,} first-year month-to-month customers, assuming no effect")
    print("   on customers who already have support or have no internet service.")


def report_contract(customers):
    results, sparse = [], []
    for service, label in SERVICE_LABELS.items():
        service_customers = customers.loc[customers["internetService"].eq(service)]
        monthly = service_customers.loc[service_customers["contract"].eq(MONTHLY)]
        annual = service_customers.loc[service_customers["contract"].eq(ANNUAL)]
        for low, high in TENURE_BANDS:
            recipients = monthly.loc[monthly["tenure"].between(low, high)]
            comparison = annual.loc[annual["tenure"].between(low, high)]
            months = f"{low}–{high} months" if np.isfinite(high) else f"{low}+ months"
            segment = f"{label}, {months}"
            # Do not rank cells with few examples of either contract.
            if min(len(recipients), len(comparison)) < MIN_COMPARISON:
                sparse.append(f"{segment} ({len(recipients)}/{len(comparison)})")
                continue
            before = predict_churn(recipients, recipients).mean()
            after = predict_churn(comparison, recipients).mean()
            results.append((before - after, segment, before, after, len(recipients)))

    print("\n2. Moving month-to-month customers onto one-year contracts")
    print("   Estimated churn if current month-to-month customers in each group switch.")
    print("   Ranked by the estimated drop per 100 customers who switch.")
    for drop, segment, before, after, count in sorted(results, reverse=True):
        print(f"   {segment}: {before:.1%} to {after:.1%} "
              f"({drop * 100:+.1f} points of reduction, {count:,} monthly customers)")
    print("   Too few examples to rank (month-to-month / one-year customer counts):")
    for segment in sparse:
        print(f"   - {segment}")
    print("   The data has no discount or offer-response history. These estimates apply")
    print("   to customers who switch. Offer results also depend on how many accept.")


def main():
    customers = load_customers()
    report_support(customers)
    report_contract(customers)
    print("\nThese are estimates from comparisons of existing customers with similar")
    print("recorded characteristics. Customers chose their plans, so unmeasured")
    print("differences may explain some of the apparent benefit.")


if __name__ == "__main__":
    main()
