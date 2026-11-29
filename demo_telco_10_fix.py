"""Estimate churn changes for two proposed retention offers."""

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_telco_01_remember import DATA, MIN_GROUP_SIZE, SERVICES
from demo_telco_02_remember import MONTHLY_BILL
from demo_telco_07_blame import CONTROLS, model_coefficient, within_bundle


MONTHLY = "Month_to_month"
ANNUAL = "One_year"
SUPPORT = "techSupport"
INTERNET_LABELS = {"DSL": "DSL", "Fiber_optic": "Fiber", "No": "No internet"}
MIN_ANNUAL = 30


def assess_support(customers):
    print("1. How much could free tech support reduce first-year churn?")
    eligible = customers.loc[
        customers["contract"].eq(MONTHLY) & customers["tenure"].between(0, 12)
        & customers[SUPPORT].isin(["Yes", "No"])
    ].copy()
    eligible["has_support"] = eligible[SUPPORT].eq("Yes").astype(float)
    other_services = [service for service in SERVICES if service != SUPPORT]
    matched = within_bundle(eligible, other_services, "has_support")
    if matched.empty:
        print("  The records contain no comparable plans with and without tech support.")
        return

    target = eligible.loc[matched.index].query("has_support == 0")
    change = model_coefficient(matched, "left", "has_support", include_bill=True)
    baseline = target["left"].mean()
    direction = "lower" if change < 0 else "higher"
    print(f"  Estimated churn is {abs(change) * 100:.1f} percentage points {direction} "
          f"with support at the same monthly bill, from {baseline:.1%} to "
          f"about {baseline + change:.1%}.")
    print(f"  That estimate applies to {len(target):,} of the "
          f"{eligible[SUPPORT].eq('No').sum():,} eligible customers without support. "
          "It uses plans with the same other services and adjusts for tenure, "
          "customer demographics and billing preferences.")


def assess_contracts(customers):
    print("\n2. Which customers could benefit most from switching to a one-year contract?")
    print("  Ranked by estimated churn reduction per 100 customers who switch, "
          "assuming their monthly bill stays the same.")
    contracts = customers.loc[customers["contract"].isin([MONTHLY, ANNUAL])]
    numeric = ["tenure", MONTHLY_BILL]
    categorical = [*SERVICES, *CONTROLS, "contract"]
    preprocessing = make_column_transformer(
        (StandardScaler(), numeric),
        (OneHotEncoder(handle_unknown="ignore"), categorical),
    )
    model = make_pipeline(preprocessing, LogisticRegression(max_iter=1000))
    features = numeric + categorical
    estimates = []
    sparse = []
    for (internet, first_year), group in contracts.groupby(
        ["internetService", contracts["tenure"].le(12)]
    ):
        label = f"{INTERNET_LABELS[internet]}, {'first year' if first_year else 'after year one'}"
        annual = group.loc[group["contract"].eq(ANNUAL)]
        # Only score monthly customers within the observed annual tenure range.
        monthly = group.loc[
            group["contract"].eq(MONTHLY)
            & group["tenure"].between(annual["tenure"].min(), annual["tenure"].max())
        ]
        if len(monthly) < MIN_GROUP_SIZE or len(annual) < MIN_ANNUAL:
            sparse.append(f"{label} ({len(annual):,} on one-year plans)")
            continue

        comparison = pd.concat([monthly, annual])
        model.fit(comparison[features], comparison["left"])
        current, switched = [
            model.predict_proba(monthly[features].assign(contract=term))[:, 1].mean()
            for term in (MONTHLY, ANNUAL)
        ]
        estimates.append((current - switched, label, current, switched, len(monthly), len(annual)))

    for reduction, label, current, switched, monthly_count, annual_count in sorted(
        estimates, reverse=True
    ):
        print(f"  {label}: {100 * reduction:+.1f} percentage points of reduction "
              f"({current:.1%} to {switched:.1%}, based on {monthly_count:,} monthly "
              f"and {annual_count:,} one-year customers).")
    if sparse:
        print("  Too few comparable records to rank " + ", ".join(sparse) + ".")
    print("  The comparison adjusts for time as a customer, services, demographics and billing. "
          "It cannot estimate how many customers would accept a discount or how much to offer.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    for field in ["tenure", MONTHLY_BILL]:
        customers[field] = pd.to_numeric(customers[field], errors="coerce")
    customers["left"] = customers["churn"].eq("Yes").astype(float)
    customers["tenure_band"] = pd.cut(
        customers["tenure"], [-1, 6, 12, 24, 48, float("inf")]
    )
    customers = customers.dropna(subset=[*SERVICES, *CONTROLS, "contract", MONTHLY_BILL])
    assess_support(customers)
    assess_contracts(customers)
    print("\nBoth estimates come from historical customer comparisons. People who chose "
          "support or a longer contract may already have been more likely to stay. "
          "A small randomized offer would measure how much churn the offer actually prevents.")


if __name__ == "__main__":
    main()
