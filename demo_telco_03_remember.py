"""Summarize observed churn by phone lines and by low-cost contract group."""

import csv
from collections import Counter
from pathlib import Path
from statistics import quantiles


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def rate(counts):
    return counts["Yes"] / counts.total()


def describe(counts):
    return f'{counts["Yes"]:,} of {counts.total():,} left ({rate(counts):.1%})'


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        customers = [row for row in csv.DictReader(source) if row["churn"] in ("Yes", "No")]

    by_lines = {value: Counter() for value in ("No", "Yes", "No_phone_service")}
    for customer in customers:
        lines = customer["multipleLines"]
        if lines in by_lines:
            by_lines[lines][customer["churn"]] += 1

    single = by_lines["No"]
    multiple = by_lines["Yes"]
    difference = rate(multiple) - rate(single)
    print("Are customers with more phone lines less likely to switch?")
    if difference:
        answer, direction = ("Yes", "less") if difference < 0 else ("No", "more")
        print(f"{answer}. Customers with multiple lines were {abs(difference) * 100:.1f}"
              + f" percentage points {direction} likely to leave than those with one line.")
    else:
        print("Customers with one line and multiple lines left at the same rate.")
    print(f"  One line: {describe(single)}")
    print(f"  Multiple lines: {describe(multiple)}")
    print(f'  No phone service, shown separately: {describe(by_lines["No_phone_service"])}')
    print("These are observed churn rates. They do not show what adding a line would do.")

    billed = [
        (float(row["MonthlyCharges-"]), row["contract"], row["churn"])
        for row in customers
        if row["MonthlyCharges-"].strip() not in ("?", "")
    ]
    cutoff = quantiles([charge for charge, _, _ in billed], n=4, method="inclusive")[0]
    by_contract = {
        "Month_to_month": Counter(),
        "One_year": Counter(),
        "Two_year": Counter(),
    }
    for charge, contract, churn in billed:
        if charge <= cutoff and contract in by_contract:
            by_contract[contract][churn] += 1

    labels = {
        "Month_to_month": "Month-to-month",
        "One_year": "One-year contract",
        "Two_year": "Two-year contract",
    }
    ranked = sorted(
        (contract for contract in by_contract if by_contract[contract]),
        key=lambda contract: rate(by_contract[contract]),
    )
    lowest = ranked[0]
    print("\nWhich low-paying customers are the lowest priority for promotions?")
    print(f"Start with customers on a {labels[lowest].lower()} paying ${cutoff:.2f} or less "
          f"per month. Only {describe(by_contract[lowest])}.")
    print("That monthly bill cutoff is the 25th percentile. Churn by contract at or below it:")
    for contract in ranked:
        print(f"  {labels[contract]}: {describe(by_contract[contract])}")


if __name__ == "__main__":
    main()
