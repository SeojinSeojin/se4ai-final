"""Summarize observed churn by phone lines and low-cost contract group."""

from collections import defaultdict
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
LOW_MONTHLY_CHARGE = 30
LINE_GROUPS = {
    "No_phone_service": "No phone service",
    "No": "One phone line",
    "Yes": "Multiple phone lines",
}
CONTRACT_GROUPS = {
    "Month_to_month": "Month-to-month",
    "One_year": "One-year contract",
    "Two_year": "Two-year contract",
}


def churn_rate(group):
    return group.has.get("Yes", 0) / group.n


def describe(group):
    return f"{group.has.get('Yes', 0):,} of {group.n:,} left ({churn_rate(group):.1%})"


def main():
    records = ezr.csv(str(DATA))
    columns = {name: index for index, name in enumerate(next(records))}
    churn_col = columns["churn"]
    lines_col = columns["multipleLines"]
    charge_col = columns["MonthlyCharges-"]
    contract_col = columns["contract"]

    by_lines = defaultdict(ezr.Sym)
    low_cost_by_contract = defaultdict(ezr.Sym)
    overall = ezr.Sym()
    for row in records:
        churn = row[churn_col]
        if churn not in ("Yes", "No"):
            continue

        ezr.add(overall, churn)
        lines = row[lines_col]
        if lines in LINE_GROUPS:
            ezr.add(by_lines[lines], churn)

        charge = row[charge_col]
        contract = row[contract_col]
        if charge != "?" and charge <= LOW_MONTHLY_CHARGE and contract in CONTRACT_GROUPS:
            ezr.add(low_cost_by_contract[contract], churn)

    print("Are customers with more lines less likely to switch?")
    for key, label in LINE_GROUPS.items():
        print(f"  {label}: {describe(by_lines[key])}")
    difference = churn_rate(by_lines["Yes"]) - churn_rate(by_lines["No"])
    if difference > 0:
        print(f"  No. Multiple-line customers left {difference * 100:.1f} percentage points more often than single-line customers.")
    elif difference < 0:
        print(f"  Yes. Multiple-line customers left {-difference * 100:.1f} percentage points less often than single-line customers.")
    else:
        print("  Both groups left at the same rate.")
    print("  These are observed rates, so they cannot establish the effect of adding a line.")

    print("\nWhich low-paying customers are the lowest priority for promotions?")
    print(f"  Using ${LOW_MONTHLY_CHARGE} per month or less as the cutoff for low-paying:")
    for key, label in CONTRACT_GROUPS.items():
        print(f"  {label}: {describe(low_cost_by_contract[key])}")

    lowest = min(low_cost_by_contract, key=lambda key: churn_rate(low_cost_by_contract[key]))
    print(f"  Lowest priority: customers paying ${LOW_MONTHLY_CHARGE} or less per month on a "
          f"{CONTRACT_GROUPS[lowest].lower()}.")
    print(f"  Across all customers, {describe(overall)}.")


if __name__ == "__main__":
    main()
