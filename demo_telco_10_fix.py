"""Estimate churn under two hypothetical retention offers."""

import pandas as pd

from demo_marketing_01_remember import load_customers
from demo_telco_04_remember_guess import BILL
from demo_telco_05_blame import churn_model
from demo_telco_07_blame import difference, rate

MONTHLY = "Month_to_month"
ANNUAL = "One_year"
INTERNET = {"DSL": "DSL", "Fiber_optic": "Fiber", "No": "No internet"}
FIRST_YEAR = "first year (0–12 months)"
LATER = "after the first year"


def show_support(model, monthly):
    first_year = monthly.loc[monthly["tenure"].between(0, 12)]
    eligible = first_year["internetService"].isin(["DSL", "Fiber_optic"])
    eligible &= first_year["techSupport"].eq("No")
    recipients = first_year.loc[eligible]
    before = rate(model, recipients, recipients[BILL])
    after = rate(model, recipients, recipients[BILL], techSupport="Yes")
    overall = rate(model, first_year, first_year[BILL])
    projected = overall + (after - before) * eligible.mean()

    print("1. Free tech support in the first year")
    print(f"   For {len(recipients):,} month-to-month customers with internet and no tech "
          f"support, estimated churn goes from {before:.1f}% to {after:.1f}% "
          f"({difference(after, before)}) if they all take the add-on at the same bill.")
    print(f"   Across all {len(first_year):,} first-year month-to-month customers, "
          f"estimated churn goes from {overall:.1f}% to {projected:.1f}% "
          f"({difference(projected, overall)}).")


def show_contracts(model, features):
    comparable = features.loc[features["contract"].isin([MONTHLY, ANNUAL])
                              & features["tenure"].ge(0)]
    tenure = comparable["tenure"].le(12).map({True: FIRST_YEAR, False: LATER})
    segments = []
    sparse = []
    for (internet, period), group in comparable.groupby(["internetService", tenure]):
        monthly = group.loc[group["contract"].eq(MONTHLY)]
        annual_count = group["contract"].eq(ANNUAL).sum()
        label = f"{INTERNET[internet]}, {period}"
        if min(len(monthly), annual_count) < 30:
            sparse.append(f"{label} ({len(monthly):,} monthly, {annual_count:,} one-year)")
            continue
        before = rate(model, monthly, monthly[BILL])
        after = rate(model, monthly, monthly[BILL], contract=ANNUAL)
        segments.append((before - after, label, len(monthly), before, after))

    print("\n2. Which customers could benefit most from switching to a one-year contract?")
    print("   Ranked by estimated churn reduction if customers switch at their current bill.")
    print("   The discount amount and how many customers would accept the offer are unknown.")
    print("   Each segment has at least 30 historical customers on each contract type.")
    for _, label, count, before, after in sorted(segments, reverse=True):
        print(f"   - {label} ({count:,} month-to-month customers) — {before:.1f}% "
              f"to {after:.1f}% ({difference(after, before)})")
    for label in sparse:
        print(f"   Too few records to rank {label}.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    features = customers.drop(columns=["churn", "customerID", "csv_line", "TotalCharges-"])
    features = features.loc[:, ~features.columns.str.endswith("X")].copy()
    numeric = [name for name in features if name[0].isupper() or name == "tenure"]
    features[numeric] = features[numeric].apply(pd.to_numeric, errors="coerce")
    model = churn_model(features).fit(features, customers["churn"].eq("Yes"))

    show_support(model, features.loc[features["contract"].eq(MONTHLY)])
    show_contracts(model, features)
    print("\nThese estimates compare historical customers with similar recorded details. "
          "Actual churn reductions from either offer are unknown. A small randomized "
          "pilot could measure uptake and churn before committing the full budget.")


if __name__ == "__main__":
    main()
