"""Summarize monthly bills and observed churn for the telco customers."""

import csv
from decimal import Decimal
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
TOP_COUNT = 5
ADD_ONS = (
    ("onlineSecurity", "online security"),
    ("onlineBackup", "online backup"),
    ("deviceProtection", "device protection"),
    ("techSupport", "tech support"),
    ("streamingTV", "streaming TV"),
    ("streamingMovies", "streaming movies"),
)
HOUSEHOLDS = (
    (("Yes", "Yes"), "Partner and dependents"),
    (("Yes", "No"), "Partner only"),
    (("No", "Yes"), "Dependents only"),
    (("No", "No"), "Neither partner nor dependents"),
)


def describe_services(row):
    phone = {
        "Yes": "phone service",
        "No": "no phone service",
    }.get(row["phoneService"], "phone service unknown")
    if row["phoneService"] == "Yes":
        lines = {"Yes": "multiple lines", "No": "single line"}
        phone += f" ({lines.get(row['multipleLines'], 'line count unknown')})"

    internet = {
        "DSL": "DSL internet",
        "Fiber_optic": "fiber-optic internet",
        "No": "no internet service",
    }.get(row["internetService"], "internet service unknown")
    services = [phone, internet]
    services.extend(label for field, label in ADD_ONS if row[field] == "Yes")
    unknown = [label for field, label in ADD_ONS if row[field].strip() in ("", "?")]
    if unknown:
        services.append("status unknown for " + ", ".join(unknown))
    return ", ".join(services)


def print_highest_bills(rows):
    bills = [
        (Decimal(row["MonthlyCharges-"]), row)
        for row in rows
        if row["MonthlyCharges-"].strip() not in ("", "?")
    ]
    bills.sort(key=lambda bill: (-bill[0], bill[1]["customerID"]))

    print(f"Highest monthly bills (top {TOP_COUNT}, including ties)")
    if bills:
        cutoff = bills[min(TOP_COUNT, len(bills)) - 1][0]
        for amount, row in bills:
            if amount < cutoff:
                break
            print(f"  {row['customerID']} pays ${amount:,.2f} per month for "
                  f"{describe_services(row)}.")
    else:
        print("  No monthly bills were recorded.")
    skipped = len(rows) - len(bills)
    if skipped:
        print(f"  Customers with missing monthly bills excluded: {skipped:,}.")


def print_household_churn(rows):
    groups = {key: [] for key, _ in HOUSEHOLDS}
    excluded = 0
    for row in rows:
        key = (row["partner"], row["dependents"])
        if key in groups and row["churn"] in ("Yes", "No"):
            groups[key].append(row["churn"])
        else:
            excluded += 1

    print("\nHow often customers left, by household")
    rates = []
    for key, label in HOUSEHOLDS:
        outcomes = groups[key]
        if outcomes:
            left = outcomes.count("Yes")
            rate = left / len(outcomes)
            rates.append((rate, label))
            print(f"  {label}: {rate:.1%} left ({left:,} of {len(outcomes):,}).")
        else:
            print(f"  {label}: no customers with a known churn outcome.")

    if len(rates) > 1:
        lowest, low_label = min(rates)
        highest, high_label = max(rates)
        if highest > lowest:
            print(f"  {high_label} had the highest observed churn and "
                  f"{low_label.lower()} had the lowest, a gap of "
                  f"{(highest - lowest) * 100:.1f} percentage points.")
    if excluded:
        print(f"  Customers with unknown household or churn status excluded: {excluded:,}.")
    print("  These figures describe past churn. Other customer differences may "
          "also contribute to the gap between groups.")


def main():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    print_highest_bills(rows)
    print_household_churn(rows)


if __name__ == "__main__":
    main()
