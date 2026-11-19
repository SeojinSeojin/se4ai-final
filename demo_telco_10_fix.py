"""Estimate churn differences for two targeted retention offers."""

import pandas as pd

from demo_marketing_01_remember import load_customers
from demo_telco_07_blame import describe_gap, fitted_model

MONTHLY = "Month_to_month"
ANNUAL = "One_year"


def compare_profiles(training, left, eligible, **changes):
    model = fitted_model(training, left.loc[training.index])
    return eligible.assign(
        before=model.predict_proba(eligible)[:, 1],
        after=model.predict_proba(eligible.assign(**changes))[:, 1],
    )


def free_support(features, left):
    first_year = features.loc[
        features["contract"].eq(MONTHLY)
        & features["tenure"].between(0, 12)
        & features["internetService"].isin(["DSL", "Fiber_optic"])
        & features["techSupport"].isin(["No", "Yes"])
    ]
    eligible = first_year.loc[first_year["techSupport"].eq("No")]
    scores = compare_profiles(first_year, left, eligible, techSupport="Yes")
    print("Free tech support during the first year")
    print(f"For {len(scores):,} month-to-month internet customers in their first "
          "12 months who lack tech support, estimated churn goes from "
          f"{describe_gap(scores.before.mean(), scores.after.mean())} "
          "if tech support is added and their monthly bill stays the same.")


def annual_contract(features, left):
    training = features.loc[features["contract"].isin([MONTHLY, ANNUAL])]
    eligible = training.loc[training["contract"].eq(MONTHLY) & training["tenure"].notna()]
    scores = compare_profiles(training, left, eligible, contract=ANNUAL)
    segments = pd.cut(
        scores["tenure"], [-1, 3, 12, 24, float("inf")],
        labels=["0–3 months", "4–12 months", "13–24 months", "25+ months"],
    )
    ranking = scores.groupby(segments, observed=True).agg(
        customers=("before", "size"), before=("before", "mean"), after=("after", "mean"),
    )
    ranking = ranking.assign(drop=ranking.before - ranking.after).sort_values(
        "drop", ascending=False,
    )
    print("\nDiscount to switch customers to a one-year contract")
    print(f"Start by testing customers with {ranking.index[0]} of tenure. They have "
          "the largest estimated churn drop per customer who switches.")
    for segment, row in ranking.iterrows():
        print(f"- {segment} as a customer ({row.customers:,.0f} profiles). "
              f"Estimated churn goes from {describe_gap(row.before, row.after)}.")
    print("The comparison holds the monthly bill fixed and assumes the customer "
          "switches. The records do not show how many would accept a discount "
          "or how the discount itself would affect churn.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    # Tenure is a month count. Omit the ID and the cumulative lifetime bill.
    features = customers.drop(columns=["customerID", "TotalCharges", "churn"])
    features["tenure"] = pd.to_numeric(features["tenure"], errors="coerce")
    left = customers["churn"].eq("Yes")
    free_support(features, left)
    annual_contract(features, left)
    print("\nThese estimates compare historical customer profiles. The file gives "
          "no churn time window. A small trial with a comparison group would "
          "measure what each offer actually does.")


if __name__ == "__main__":
    main()
