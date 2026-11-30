"""Estimate two retention scenarios from the historical churn records."""

import pandas as pd
from sklearn.linear_model import LogisticRegression

from demo_telco_01_remember import TELCO_DATA, load_customers
from demo_telco_07_blame import BILL, churn_rate, fit_model


MONTHLY = "Month_to_month"
ANNUAL = "One_year"


def scenario(accounts, left, target, field, before, after):
    model = fit_model(accounts, left.loc[accounts.index], LogisticRegression(max_iter=1000))
    return tuple(churn_rate(model, target, **{field: value}) for value in (before, after))


def free_support(features, left):
    first_year = features.loc[features["contract"].eq(MONTHLY) & features["tenure"].between(0, 12)]
    examples = first_year.loc[
        first_year["internetService"].isin(["DSL", "Fiber_optic"])
        & first_year["techSupport"].isin(["No", "Yes"])
    ]
    eligible = examples.loc[examples["techSupport"].eq("No")]
    before, after = scenario(examples, left, eligible, "techSupport", "No", "Yes")
    drop = 100 * (before - after)
    overall = drop * len(eligible) / len(first_year)

    print("What if we gave first-year month-to-month customers free tech support?")
    print(f"  {len(eligible):,} of {len(first_year):,} customers had internet and lacked tech support.")
    print(f"  If they all added support at their current bill, estimated churn would go")
    print(f"  from {before:.1%} to {after:.1%} ({drop:+.1f} percentage points of churn reduction).")
    print(f"  Across the whole first-year group, that's a {overall:+.1f}-point reduction")
    print("  assuming everyone else is unaffected.")


def annual_contract(features, left):
    accounts = features.loc[features["contract"].isin([MONTHLY, ANNUAL])]
    tenure = pd.cut(accounts["tenure"], [-1, 12, 24, float("inf")],
                    labels=["First year", "Second year", "More than two years"])
    internet = accounts["internetService"].map(
        {"DSL": "DSL", "Fiber_optic": "fiber", "No": "no internet"}
    )
    results = []
    sparse = []
    for (years, service), group in accounts.groupby([tenure, internet], observed=True):
        monthly = group.loc[group["contract"].eq(MONTHLY)]
        if min(len(monthly), len(group) - len(monthly)) < 20:
            sparse.append(f"{years}, {service}")
            continue
        before, after = scenario(group, left, monthly, "contract", MONTHLY, ANNUAL)
        results.append((before - after, years, service, len(monthly), before, after))

    print("\nWhich customers should we target with a discount for switching to one year?")
    print("  Ranked by estimated churn reduction if customers switch.")
    print("  The comparison holds the monthly bill fixed. The discount is an incentive")
    print("  to switch, and these records can't estimate uptake or the discount's own effect.")
    print("  Each ranked group had at least 20 historical customers on each contract.")
    for drop, years, service, count, before, after in sorted(results, reverse=True):
        print(f"  {years}, {service} ({count:,} month-to-month) | "
              f"{before:.1%} to {after:.1%} churn | {100 * drop:+.1f} points of reduction")


    if sparse:
        print(f"  Too few records on one of the contracts to rank {'; '.join(sparse)}.")


def main():
    customers = load_customers(TELCO_DATA)
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].dropna(subset=[BILL])
    features = customers.drop(columns=["customerID", "churn", "TotalCharges"]).assign(
        tenure=pd.to_numeric(customers["tenure"], errors="coerce")
    )
    left = customers["churn"].eq("Yes")
    free_support(features, left)
    annual_contract(features, left)
    print("\nThese estimates reflect historical patterns with other recorded details held fixed.")
    print("  A small randomized offer test would measure how many customers actually stay.")


if __name__ == "__main__":
    main()
