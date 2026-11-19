"""Summarize observed customer churn and identify a low-cost, low-churn group."""

import csv
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def describe(counts):
    total = counts.total()
    if not total:
        return "no customers with known churn status"
    left = counts["Yes"]
    return f"{left:,} of {total:,} left ({left / total:.1%})"


def main():
    lines = defaultdict(Counter)
    charged_customers = []
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            churn = row["churn"].strip()
            phone_lines = row["multipleLines"].strip()
            charge = row["MonthlyCharges-"].strip()
            contract = row["contract"].strip()
            if churn in {"Yes", "No"}:
                lines[phone_lines][churn] += 1
            if charge not in {"", "?"}:
                charged_customers.append((Decimal(charge), contract, churn))

    print("Are customers with more phone lines less likely to leave?")
    for value, label in [("No", "One line"), ("Yes", "Multiple lines"),
                         ("No_phone_service", "No phone service")]:
        print(f"  {label}: {describe(lines[value])}")

    one_line = lines["No"]
    multi_line = lines["Yes"]
    if one_line and multi_line:
        difference = 100 * (multi_line["Yes"] / multi_line.total()
                            - one_line["Yes"] / one_line.total())
        if difference > 0:
            print(f"  No. Customers with multiple lines left {difference:.1f} percentage points more often.")
        elif difference < 0:
            print(f"  Yes. Customers with multiple lines left {-difference:.1f} percentage points less often.")
        else:
            print("  Both groups left at the same rate.")
        print("  These are overall rates. The data records whether a customer left, regardless of destination.")

    print("\nWhich customers are the lowest priority for retention promotions?")
    if not charged_customers:
        print("  No monthly charges are available.")
        return

    # Use the nearest-rank 25th percentile and include ties at the cutoff.
    charges = sorted(charge for charge, _, _ in charged_customers)
    cutoff = charges[(len(charges) + 3) // 4 - 1]
    contracts = defaultdict(Counter)
    labels = {"Month_to_month": "Month-to-month", "One_year": "One-year contract",
              "Two_year": "Two-year contract"}
    for charge, contract, churn in charged_customers:
        if charge <= cutoff and contract in labels and churn in {"Yes", "No"}:
            contracts[contract][churn] += 1

    print(f"  Low monthly bill means ${cutoff:,.2f} or less (the lowest quarter of monthly bills).")
    for contract, label in labels.items():
        print(f"  {label}: {describe(contracts[contract])}")

    # Require enough customers for the rate to be informative for a promotion.
    eligible = [contract for contract, counts in contracts.items() if counts.total() >= 30]
    if eligible:
        lowest = min(eligible, key=lambda contract: (
            contracts[contract]["Yes"] / contracts[contract].total(),
            -contracts[contract].total(),
        ))
        print(f"  Give lowest priority to customers on a {labels[lowest].lower()} "
              f"who pay ${cutoff:,.2f} a month or less. In this group, {describe(contracts[lowest])}.")
    else:
        print("  No contract group has at least 30 low-bill customers with known churn status.")


if __name__ == "__main__":
    main()
