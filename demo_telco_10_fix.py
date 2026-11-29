"""Estimate churn changes for two retention offers using historical accounts."""

import pandas as pd

from demo_marketing_01_remember import load_customers
from demo_telco_01_remember import readable
from demo_telco_03_remember import BILL
from demo_telco_05_blame import payment_model
from demo_telco_07_blame import ACCOUNT, OTHER_SERVICES, STREAMING, churn_rate


FEATURES = ACCOUNT + OTHER_SERVICES + STREAMING + [BILL]
MONTHLY = "Month_to_month"
ANNUAL = "One_year"


def compare(accounts, field, current, proposed):
    features = accounts[FEATURES]
    model = payment_model(features).fit(features, accounts["left"])
    eligible = features.loc[features[field].eq(current)]
    return (
        churn_rate(model, eligible),
        churn_rate(model, eligible.assign(**{field: proposed})),
        len(eligible),
    )


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].assign(
        left=lambda rows: rows["churn"].eq("Yes"),
        Tenure=lambda rows: pd.to_numeric(rows["tenure"], errors="coerce"),
    ).dropna(subset=["Tenure"])
    first_year = customers.loc[
        customers["Tenure"].between(0, 12) & customers["contract"].eq(MONTHLY)
        & customers["internetService"].isin(["DSL", "Fiber_optic"])
        & customers["techSupport"].isin(["No", "Yes"])
    ]

    before, after, count = compare(first_year, "techSupport", "No", "Yes")
    print("1. Free tech support in the first year")
    print(f"Among {count:,} month-to-month internet customers in months 0–12 "
          f"who lack tech support, estimated churn goes from {before:.1%} "
          f"to {after:.1%} if all add it at the same bill. "
          f"That's {100 * abs(before - after):.1f} percentage points "
          f"{'lower' if after <= before else 'higher'}.")
    print(f"The comparison included {first_year['techSupport'].eq('Yes').sum():,} "
          "first-year month-to-month customers who already had support.")

    contracts = customers.loc[customers["contract"].isin([MONTHLY, ANNUAL])].copy()
    contracts["tenure_band"] = pd.cut(
        contracts["Tenure"], [-1, 12, 24, 48, float("inf")],
        labels=["0–12 months", "13–24 months", "25–48 months", "49+ months"],
    )
    results = []
    skipped = 0
    for (tenure, internet), segment in contracts.groupby(
        ["tenure_band", "internetService"], observed=True
    ):
        annual_count = segment["contract"].eq(ANNUAL).sum()
        monthly_count = len(segment) - annual_count
        if min(annual_count, monthly_count) < 30 or segment["left"].nunique() < 2:
            skipped += 1
            continue
        before, after, count = compare(segment, "contract", MONTHLY, ANNUAL)
        label = "No internet" if internet == "No" else readable(internet)
        results.append((before - after, label, tenure, before, after, count, annual_count))

    print("\n2. Moving month-to-month customers to one-year contracts")
    print("Ranked by the estimated drop among customers who switch, "
          "with the monthly bill held fixed. pp means percentage points.")
    print(f"{'Customer segment':<29} {'Current':>8} {'1-year':>8} {'Drop':>10}"
          f" {'Monthly accounts':>16} {'1-year examples':>16}")
    for drop, label, tenure, before, after, count, annual_count in sorted(results, reverse=True):
        print(f"{f'{label}, {tenure}':<29} {before:>8.1%} {after:>8.1%}"
              f" {100 * drop:>+7.1f} pp {count:>16,} {annual_count:>16,}")
    print(f"Each ranked segment has at least 30 accounts on each contract type "
          f"and both churn outcomes. {skipped} segments fell short of these requirements.")
    print("\nThese are comparisons of similar accounts in historical records. "
          "A small randomized offer test can measure how many accept and how many "
          "departures the offers prevent. The contract ranking estimates the "
          "change from switching and leaves out any direct effect of the discount.")


if __name__ == "__main__":
    main()
