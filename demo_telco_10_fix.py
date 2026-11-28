"""Estimate adjusted churn differences for two proposed retention offers."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "Month_to_month"
ANNUAL = "One_year"
MIN_PER_PLAN = 25

# Use observed household and service characteristics. Charges can reflect
# the plan or add-on itself, and total charges also reflect time on service.
CUSTOMER_FEATURES = [
    "gender", "SeniorCitizen", "partner", "dependents", "TenureMonths",
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "streamingTV", "streamingMovies",
]
INTERNET_LABELS = {"DSL": "DSL", "Fiber_optic": "fiber internet", "No": "no internet"}
TENURE_BANDS = [(0, 12, "0–12 months"), (13, 24, "13–24 months"),
                (25, float("inf"), "25+ months")]


def churn_scenarios(customers, treatment, current, proposed, features):
    """Fit an adjusted outcome model and score current customers both ways."""
    columns = [*features, treatment]
    numeric = [name for name in columns if name[0].isupper()]
    symbolic = [name for name in columns if name not in numeric]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", OneHotEncoder(handle_unknown="ignore"), symbolic),
    ])
    model = make_pipeline(preprocess, LogisticRegression(max_iter=1000))
    model.fit(customers[columns], customers["churn"].eq("Yes"))

    target = customers.loc[customers[treatment].eq(current), columns]
    current_risk = model.predict_proba(target)[:, 1].mean()
    proposed_risk = model.predict_proba(target.assign(**{treatment: proposed}))[:, 1].mean()
    return current_risk, proposed_risk


def describe_change(current, proposed):
    points = 100 * (current - proposed)
    direction = "lower" if points >= 0 else "higher"
    return f"{current:.1%} to {proposed:.1%} ({abs(points):.1f} percentage points {direction})"


def main():
    customers = pd.read_csv(DATA, na_values=["?"], skipinitialspace=True)
    # The MOOT header treats tenure as symbolic. Derive elapsed months from
    # its labels because tenure has a natural order and defines eligibility.
    customers["TenureMonths"] = pd.to_numeric(customers["tenure"], errors="coerce")
    customers["SeniorCitizen"] = pd.to_numeric(customers["SeniorCitizen"], errors="coerce")
    customers = customers[customers["churn"].isin(["Yes", "No"])]

    support = customers[
        customers["contract"].eq(MONTHLY)
        & customers["TenureMonths"].between(0, 12)
        & customers["internetService"].isin(["DSL", "Fiber_optic"])
        & customers["techSupport"].isin(["No", "Yes"])
    ]
    current, proposed = churn_scenarios(support, "techSupport", "No", "Yes", CUSTOMER_FEATURES)
    counts = support["techSupport"].value_counts()
    print("1. Free tech support for first-year month-to-month customers")
    print(f"   Estimated churn among eligible customers goes from {describe_change(current, proposed)}.")
    print(f"   Eligible customers have internet and lack tech support. The comparison used")
    print(f"   {counts['No']:,} customers without support and {counts['Yes']:,} with support.")

    contracts = customers[customers["contract"].isin([MONTHLY, ANNUAL])]
    ranked = []
    thin = []
    for internet, label in INTERNET_LABELS.items():
        for low, high, tenure_label in TENURE_BANDS:
            segment = contracts[
                contracts["internetService"].eq(internet)
                & contracts["TenureMonths"].between(low, high)
            ]
            segment_name = f"{label}, {tenure_label}"
            monthly_count = segment["contract"].eq(MONTHLY).sum()
            annual_count = segment["contract"].eq(ANNUAL).sum()
            if min(monthly_count, annual_count) < MIN_PER_PLAN or segment["churn"].nunique() < 2:
                thin.append(f"{segment_name} ({monthly_count:,} monthly / {annual_count:,} one-year)")
                continue
            current, proposed = churn_scenarios(
                segment, "contract", MONTHLY, ANNUAL, [*CUSTOMER_FEATURES, "techSupport"],
            )
            ranked.append((current - proposed, segment_name, current, proposed,
                           monthly_count, annual_count))

    print("\n2. Moving month-to-month customers to one-year contracts")
    print("   Segments ranked by estimated churn reduction among customers who switch.")
    for _, name, current, proposed, monthly_count, annual_count in sorted(ranked, reverse=True):
        print(f"   {name} | {describe_change(current, proposed)}"
              f" | {monthly_count:,} monthly / {annual_count:,} one-year")
    if thin:
        print(f"   Too little comparison data to rank (minimum {MIN_PER_PLAN} per plan):")
        for name in thin:
            print(f"   {name}")

    print("\nThese are estimates from historical comparisons adjusted for recorded customer")
    print("and service characteristics. Customers who chose support or an annual plan may")
    print("differ in ways the data misses. The CSV gives no offer take-up rates or discount")
    print("amounts, so the effect of sending either offer and its return on budget are unknown.")


if __name__ == "__main__":
    main()
