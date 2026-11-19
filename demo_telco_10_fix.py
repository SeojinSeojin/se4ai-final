"""Use recorded churn to benchmark two proposed retention offers."""

from collections import defaultdict

import ezr
from demo_telco_01_remember import DATA
from demo_telco_07_blame import BILL, compare

MONTHLY, ANNUAL = "Month_to_month", "One_year"
INTERNET = {"DSL": "DSL", "Fiber_optic": "Fiber", "No": "No internet"}
MIN_PER_CONTRACT = 30


def support_offer(customers):
    eligible = [
        dict(row, tenure_band=(max(1, row["tenure"]) - 1) // 3)
        for row in customers
        if row["contract"] == MONTHLY and 0 <= row["tenure"] <= 12
        and row["internetService"] in ("DSL", "Fiber_optic")
        and row["techSupport"] in ("Yes", "No")
    ]
    print("1. What might free tech support do for first-year month-to-month customers?")
    print("  The historical benchmark compares internet customers with and without")
    print("  support within the same internet type and three-month tenure band.")
    compare(eligible, ("internetService", "tenure_band"),
            lambda group: lambda row: row["techSupport"] == "No",
            ("Without support", "With support"))
    print("  A positive gap means customers with support left less often.")
    print("  The drop from offering support for free is unknown. The records show")
    print("  who had support, and a randomized offer would measure the effect.")


def contract_offer(customers):
    groups = defaultdict(lambda: (ezr.Num(), ezr.Num()))
    for row in customers:
        contract, internet = row["contract"], row["internetService"]
        if contract in (MONTHLY, ANNUAL) and internet in INTERNET:
            year = max(0, row["tenure"] - 1) // 12 + 1
            ezr.add(groups[internet, year][contract == ANNUAL], row["churn"] == "Yes")

    ranked = []
    for (internet, year), (monthly, annual) in groups.items():
        if min(monthly.n, annual.n) >= MIN_PER_CONTRACT:
            before, after = ezr.mid(monthly), ezr.mid(annual)
            ranked.append((before - after, INTERNET[internet], year, monthly.n,
                           annual.n, before, after))

    print("\n2. Who should we test a discount for switching to a one-year contract on?")
    print(f"  Biggest historical churn gaps by internet type and year as a customer")
    print(f"  among groups with at least {MIN_PER_CONTRACT} records per contract type.")
    for gap, internet, year, monthly_n, annual_n, monthly_rate, annual_rate in sorted(
            ranked, reverse=True)[:3]:
        print(f"  {internet}, year {year} — {gap * 100:+.1f} percentage points. "
              f"{monthly_rate:.1%} left on month-to-month ({monthly_n:,} records) "
              f"and {annual_rate:.1%} left on one-year contracts ({annual_n:,} records).")
    if not ranked:
        print("  No segment had enough records for both contract types.")
    print("  Use these gaps to pick a pilot audience. How many customers would")
    print("  accept the discount and how much it would reduce churn are unknown.")


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    customers = [dict(zip(header, row)) for row in source]
    customers = [row for row in customers if row["churn"] in ("Yes", "No")
                 and isinstance(row["tenure"], int)]
    support_offer([row for row in customers if isinstance(row[BILL], (int, float))])
    contract_offer(customers)


if __name__ == "__main__":
    main()
