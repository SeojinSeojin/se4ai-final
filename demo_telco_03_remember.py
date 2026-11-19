"""Describe observed churn by phone lines and among low-paying customers."""

import csv
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def churn_summary(customers):
    known = [row["churn"] for row in customers if row["churn"] in {"Yes", "No"}]
    if not known:
        return "no recorded churn outcomes"
    left = known.count("Yes")
    return f"{left:,} of {len(known):,} left ({left / len(known):.1%})"


def main():
    with DATA.open(encoding="utf-8", newline="") as source:
        customers = list(csv.DictReader(source))

    print("Are customers with more lines less likely to switch?")
    print("No. Customers with multiple phone lines left more often in this data.")
    for value, label in (("No", "One phone line"), ("Yes", "Multiple phone lines")):
        group = [
            row for row in customers
            if row["phoneService"] == "Yes" and row["multipleLines"] == value
        ]
        print(f"  {label}: {churn_summary(group)}.")
    print("The comparison covers phone subscribers and measures recorded churn.")

    print()
    print("Which customers should be lowest priority for promotions?")
    billed = [
        (float(row["MonthlyCharges-"]), row)
        for row in customers
        if row["MonthlyCharges-"].strip() not in {"", "?"}
    ]
    charges = sorted(charge for charge, _ in billed)
    cutoff = charges[(len(charges) - 1) // 4]
    low_paying = [row for charge, row in billed if charge <= cutoff]

    print(f"Start with customers on two-year contracts who pay ${cutoff:,.2f} or less per month.")
    print("That price is the cutoff for the lowest quarter of monthly bills, including ties.")
    for value, label in (
        ("Two_year", "Two-year contract"),
        ("One_year", "One-year contract"),
        ("Month_to_month", "Month-to-month contract"),
    ):
        group = [row for row in low_paying if row["contract"] == value]
        print(f"  {label}: {churn_summary(group)}.")


if __name__ == "__main__":
    main()
