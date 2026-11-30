"""Estimate two retention scenarios from historical customer records."""

import pandas as pd

from demo_telco_01_remember import DATA, SERVICES
from demo_telco_02_remember import BILL
from demo_telco_05_blame import churn_model
from demo_telco_07_blame import CONTROLS

DEMOGRAPHICS = {
    "SeniorCitizen": {0: "Non-seniors", 1: "Senior citizens"},
    "gender": {"Female": "Women", "Male": "Men"},
    "partner": {"Yes": "Customers with a partner", "No": "Customers without a partner"},
    "dependents": {"Yes": "Customers with dependents", "No": "Customers without dependents"},
}
LINES = "multipleLines"


def with_bundle(customers, services):
    bundle = customers[services].fillna("?").agg("|".join, axis=1)
    typical_bill = customers[BILL].groupby(bundle).transform("median")
    return customers.assign(bundle=bundle, PriceDifference=customers[BILL] - typical_bill)


def fit(customers, changes):
    fields = [*CONTROLS, "bundle", "PriceDifference", *changes]
    model = churn_model(fields).fit(customers, customers["churn"].eq("Yes"))
    return model


def discount(customers):
    customers = with_bundle(customers.dropna(subset=[BILL]), list(SERVICES))
    model = fit(customers, [])
    cost = customers[BILL] * 0.10
    current = model.predict_proba(customers)[:, 1]
    discounted = model.predict_proba(
        customers.assign(PriceDifference=customers["PriceDifference"] - cost)
    )[:, 1]
    scenarios = []
    for field, groups in DEMOGRAPHICS.items():
        for value, label in groups.items():
            group = customers[field].eq(value)
            savings = (current - discounted)[group].sum()
            spend = cost[group].sum()
            scenarios.append((1_000 * savings / spend, label, group.sum(), savings, spend))

    print("Who should get the 10% monthly discount?")
    print("  We rank groups by estimated customers retained per $1,000 in monthly "
          "discounts, since the budget is limited. Each row is a separate offer.")
    for efficiency, label, count, retained, spend in sorted(scenarios, reverse=True):
        print(f"  {label} ({count:,}) — {efficiency:+.2f} per $1,000, "
              f"{retained:+.1f} customers at ${spend:,.0f} per month.")
    efficiency, label, *_ = max(scenarios)
    if efficiency > 0:
        print(f"  Start with {label.lower()} if you test the discount.")
    else:
        print("  The model estimates no retention gain from the discount. "
              f"If you must test one group, start with {label.lower()}.")
    print("  This estimate applies a 10% cut to each bill using historical price "
          "differences for the same services. Some discounted prices may be outside "
          "the historical range. Actual discount response is unknown.")


def free_line(customers):
    seniors = customers.loc[customers["SeniorCitizen"].eq(1)]
    phone = seniors.loc[seniors[LINES].isin(["No", "Yes"])].dropna(subset=[BILL])
    phone = with_bundle(phone, [field for field in SERVICES if field != LINES])
    comparable = phone.loc[phone.groupby("bundle")[LINES].transform("nunique").eq(2)]
    model = fit(comparable, [LINES])
    eligible = comparable.loc[comparable[LINES].eq("No")]
    current = model.predict_proba(eligible)[:, 1].mean()
    free = model.predict_proba(eligible.assign(**{LINES: "Yes"}))[:, 1].mean()
    change = free - current
    print("\nWhat if seniors were offered a free second phone line?")
    print(f"  For {len(eligible):,} seniors with one line and comparable plans, "
          f"estimated churn goes from {current:.1%} to {free:.1%} if everyone adds "
          f"the line and their bill stays the same ({100 * change:+.2f} percentage points).")
    print(f"  Across all {len(seniors):,} seniors, that is a "
          f"{100 * change * len(eligible) / len(seniors):+.2f} percentage-point "
          "change if only those modeled customers are affected.")
    print("  The estimate comes from comparing historical customers with one and "
          "multiple lines. How many seniors would accept or stay because of the "
          "free offer is unknown.")


def main():
    customers = pd.read_csv(DATA, na_values="?").drop_duplicates()
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].rename(
        columns={"tenure": "TenureMonths"}
    )
    discount(customers)
    free_line(customers)


if __name__ == "__main__":
    main()
