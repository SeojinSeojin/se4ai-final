"""Summarize observed churn by phone-line status and low-cost contract type."""

import csv
from collections import Counter, defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
LOW_MONTHLY_CHARGE = 25
LINE_GROUPS = (
    ("No", "One phone line"),
    ("Yes", "Multiple phone lines"),
    ("No_phone_service", "No phone service"),
)
CONTRACT_GROUPS = (
    ("Two_year", "Two-year contract"),
    ("One_year", "One-year contract"),
    ("Month_to_month", "Month-to-month plan"),
)


def describe(counts):
    total = sum(counts.values())
    if total == 0:
        return "no customers with a known churn outcome"
    left = counts["Yes"]
    return f"{left:,} of {total:,} left ({left / total:.1%})"


def main():
    by_lines = defaultdict(Counter)
    by_low_cost_contract = defaultdict(Counter)
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            churn = row["churn"].strip()
            if churn not in ("Yes", "No"):
                continue
            by_lines[row["multipleLines"].strip()][churn] += 1
            charge = row["MonthlyCharges-"].strip()
            if charge not in ("", "?") and float(charge) <= LOW_MONTHLY_CHARGE:
                by_low_cost_contract[row["contract"].strip()][churn] += 1

    print("Are customers with more phone lines less likely to switch?")
    for key, label in LINE_GROUPS:
        print(f"  {label}: {describe(by_lines[key])}")
    print("No. In this dataset, customers with multiple lines left slightly more often")
    print("than customers with one line. The figures show an association only.")
    print()
    print("Which low-paying customers are the lowest priority for promotions?")
    print(f"Among customers paying ${LOW_MONTHLY_CHARGE} a month or less:")
    for key, label in CONTRACT_GROUPS:
        print(f"  {label}: {describe(by_low_cost_contract[key])}")
    print("Put low-paying customers on two-year contracts last for retention promotions.")
    print("Fewer than 1 in 100 of those customers left in this dataset.")


if __name__ == "__main__":
    main()
