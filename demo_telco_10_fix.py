"""Estimate retention scenarios for customers on month-to-month contracts."""

import pandas as pd

from demo_telco_01_remember import DATA, SERVICES
from demo_telco_02_remember import BILL
from demo_telco_05_blame import churn_model
from demo_telco_07_blame import CONTROLS
from demo_telco_09_choose_fix import fit, with_bundle

MONTHLY = "Month_to_month"
ANNUAL = "One_year"
SUPPORT = "techSupport"


def support_offer(customers):
    first_year = customers.loc[
        customers["contract"].eq(MONTHLY) & customers["TenureMonths"].between(0, 12)
    ]
    internet = first_year.loc[
        first_year[SUPPORT].isin(["No", "Yes"]) & first_year[BILL].notna()
    ]
    internet = with_bundle(internet, [field for field in SERVICES if field != SUPPORT])
    comparable = internet.loc[internet.groupby("bundle")[SUPPORT].transform("nunique").eq(2)]
    eligible = comparable.loc[comparable[SUPPORT].eq("No")]
    model = fit(comparable, [SUPPORT])
    current = model.predict_proba(eligible)[:, 1].mean()
    free = model.predict_proba(eligible.assign(techSupport="Yes"))[:, 1].mean()
    drop = current - free

    print("How much could free tech support reduce first-year churn?")
    print(f"  For {len(eligible):,} month-to-month internet customers without support "
          f"and with comparable plans, estimated churn falls from {current:.1%} to "
          f"{free:.1%} if all add support for free ({100 * drop:+.1f} percentage points "
          f"of reduction, about {drop * len(eligible):.0f} fewer customers leaving).")
    print(f"  Spread across all {len(first_year):,} first-year month-to-month customers, "
          f"that's a {100 * drop * len(eligible) / len(first_year):.1f}-point reduction "
          "if only the modeled group receives support and everyone in it accepts.")
    print("  Comparable plans have the same other services and were sold both with "
          "and without support. The estimate keeps each customer's bill fixed.")


def contract_offer(customers):
    contracts = customers.loc[customers["contract"].isin([MONTHLY, ANNUAL])]
    contracts = contracts.assign(
        tenure_group=pd.cut(
            contracts["TenureMonths"], [-1, 12, 24, float("inf")],
            labels=["first year", "13–24 months", "25+ months"],
        )
    )
    plans = {"DSL": "DSL", "Fiber_optic": "Fiber internet", "No": "No internet"}
    fields = [*CONTROLS, *SERVICES, BILL]
    minimum = 50
    results = []
    for (plan, tenure), group in contracts.groupby(["internetService", "tenure_group"],
                                                     observed=True):
        monthly = group.loc[group["contract"].eq(MONTHLY)]
        annual_count = len(group) - len(monthly)
        if min(len(monthly), annual_count) < minimum:
            continue
        model = churn_model(fields).fit(group, group["churn"].eq("Yes"))
        current = model.predict_proba(monthly)[:, 1].mean()
        annual = model.predict_proba(monthly.assign(contract=ANNUAL))[:, 1].mean()
        results.append((current - annual, plans[plan], tenure, len(monthly),
                        annual_count, current, annual))

    print("\nWhich customers could benefit most from moving to a one-year contract?")
    print("  Ranked by estimated churn reduction among customers who switch, "
          "assuming the same bill and services. Each segment has at least "
          f"{minimum} historical customers on each contract type.")
    results.sort(reverse=True)
    for drop, plan, tenure, count, comparisons, current, annual in results:
        print(f"  {plan}, {tenure} — {current:.1%} to {annual:.1%}, "
              f"{100 * drop:+.1f} points of reduction "
              f"({count:,} month-to-month, {comparisons:,} one-year).")
    if results and results[0][0] > 0:
        _, plan, tenure, *_ = results[0]
        print(f"  Start a small discount test with the top-ranked segment "
              f"({plan.lower()}, {tenure}), which has the largest estimated drop per switch.")
    print("  The records give no estimate of discount take-up, the effect of a lower "
          "bill, or how much to offer.")


def main():
    customers = pd.read_csv(DATA, na_values="?").drop_duplicates()
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].rename(
        columns={"tenure": "TenureMonths"}
    )
    support_offer(customers)
    contract_offer(customers)
    print("\nBoth estimates use historical comparisons. A randomized pilot can "
          "measure how much each offer actually reduces churn.")


if __name__ == "__main__":
    main()
