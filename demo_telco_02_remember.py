"""Summarize the highest monthly bills and observed churn by household."""

import csv
from collections import Counter
from decimal import Decimal
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY_BILL = "MonthlyCharges-"
TOP_CUSTOMERS = 10
ADD_ONS = {
    "onlineSecurity": "online security",
    "onlineBackup": "online backup",
    "deviceProtection": "device protection",
    "techSupport": "tech support",
    "streamingTV": "streaming TV",
    "streamingMovies": "streaming movies",
}
HOUSEHOLDS = {
    ("Yes", "Yes"): "Partner and dependents",
    ("Yes", "No"): "Partner, no dependents",
    ("No", "Yes"): "No partner, with dependents",
    ("No", "No"): "No partner or dependents",
}


def describe_services(customer):
    phone = {
        "Yes": "phone service",
        "No": "no phone service",
    }.get(customer["phoneService"], "phone service unknown")
    if customer["multipleLines"] == "Yes":
        phone += " with multiple lines"
    elif customer["multipleLines"] == "?":
        phone += " (number of lines unknown)"

    internet = {
        "DSL": "DSL internet",
        "Fiber_optic": "fiber-optic internet",
        "No": "no internet service",
        "?": "internet service unknown",
    }.get(customer["internetService"], customer["internetService"].replace("_", " "))

    services = [phone, internet]
    services.extend(label for column, label in ADD_ONS.items() if customer[column] == "Yes")
    unknown = [label for column, label in ADD_ONS.items() if customer[column] == "?"]
    if unknown:
        services.append("status unknown for " + ", ".join(unknown))
    return "; ".join(services)


def print_highest_bills(customers):
    bills = [
        (Decimal(customer[MONTHLY_BILL]), customer)
        for customer in customers
        if customer[MONTHLY_BILL] not in ("", "?")
    ]
    bills.sort(key=lambda bill: (-bill[0], bill[1]["customerID"]))

    print(f"Customers with the {TOP_CUSTOMERS} highest monthly bills (including ties)")
    if not bills:
        print("No monthly bills were recorded.")
        return

    cutoff = bills[min(TOP_CUSTOMERS, len(bills)) - 1][0]
    for amount, customer in bills:
        if amount < cutoff:
            break
        print(f"  {customer['customerID']} | ${amount:,.2f}/month | {describe_services(customer)}")


def print_household_churn(customers):
    totals = Counter()
    churned = Counter()
    skipped = 0
    for customer in customers:
        household = (customer["partner"], customer["dependents"])
        outcome = customer["churn"]
        if household not in HOUSEHOLDS or outcome not in ("Yes", "No"):
            skipped += 1
            continue
        totals[household] += 1
        if outcome == "Yes":
            churned[household] += 1

    print("\nHow often customers left, by household")
    rates = {}
    for household, label in HOUSEHOLDS.items():
        total = totals[household]
        if total:
            left = churned[household]
            rates[household] = left / total
            print(f"  {label}: {rates[household]:.1%} ({left:,} of {total:,} customers)")
        else:
            print(f"  {label}: no records with known churn status")

    if len(rates) > 1:
        highest = max(rates, key=rates.get)
        lowest = min(rates, key=rates.get)
        gap = (rates[highest] - rates[lowest]) * 100
        if gap:
            print(f"\n  Customers in the '{HOUSEHOLDS[highest]}' group left most often.")
            print(f"  Their churn rate was {gap:.1f} percentage points above the "
                  f"'{HOUSEHOLDS[lowest]}' group.")
        else:
            print("\n  The groups with recorded outcomes had the same churn rate.")
    if skipped:
        print(f"  Excluded {skipped:,} records with unknown household or churn status.")
    print("  These rates describe past churn. They do not establish why customers left.")


def main():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        customers = list(csv.DictReader(source))

    print_highest_bills(customers)
    print_household_churn(customers)


if __name__ == "__main__":
    main()
