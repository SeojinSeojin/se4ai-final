"""Summarize monthly bills and observed churn in the telco dataset."""

import csv
from decimal import Decimal
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
BILL_LIMIT = 5
ADD_ONS = {
    "onlineSecurity": "online security",
    "onlineBackup": "online backup",
    "deviceProtection": "device protection",
    "techSupport": "tech support",
    "streamingTV": "TV streaming",
    "streamingMovies": "movie streaming",
}


def describe_services(customer):
    phone = {
        ("Yes", "Yes"): "phone with multiple lines",
        ("Yes", "No"): "phone with one line",
    }.get((customer["phoneService"], customer["multipleLines"]))
    if phone is None:
        phone = {"Yes": "phone (line count unknown)", "No": "no phone service"}.get(
            customer["phoneService"], "phone service unknown"
        )

    internet = {
        "Fiber_optic": "fiber optic internet",
        "DSL": "DSL internet",
        "No": "no internet service",
    }.get(customer["internetService"], "internet service unknown")

    services = [phone, internet]
    services.extend(label for field, label in ADD_ONS.items() if customer[field] == "Yes")
    unknown = [label for field, label in ADD_ONS.items() if customer[field] in ("?", "")]
    if unknown:
        services.append("unknown add-on status for " + ", ".join(unknown))
    return ", ".join(services)


def print_highest_bills(customers):
    bills = [
        (Decimal(customer["MonthlyCharges-"]), customer)
        for customer in customers
        if customer["MonthlyCharges-"] not in ("?", "")
    ]
    bills.sort(key=lambda entry: entry[0], reverse=True)
    print(f"Highest monthly bills (top {BILL_LIMIT}, including ties)")
    if not bills:
        print("No monthly bills are recorded.")
        return

    cutoff = bills[min(BILL_LIMIT, len(bills)) - 1][0]
    for amount, customer in bills:
        if amount < cutoff:
            break
        print(f"  {customer['customerID']} | ${amount:,.2f}/month | {describe_services(customer)}")


def print_churn_rates(customers):
    groups = {
        ("Yes", "Yes"): "Partner and dependents",
        ("Yes", "No"): "Partner, no dependents",
        ("No", "Yes"): "No partner, with dependents",
        ("No", "No"): "No partner or dependents",
    }
    totals = dict.fromkeys(groups, 0)
    departures = dict.fromkeys(groups, 0)
    excluded = 0
    for customer in customers:
        group = customer["partner"], customer["dependents"]
        churn = customer["churn"]
        if group not in groups or churn not in ("Yes", "No"):
            excluded += 1
            continue
        totals[group] += 1
        departures[group] += churn == "Yes"

    print("\nHow often customers left, by partner and dependent status")
    rates = {}
    for group, label in groups.items():
        total = totals[group]
        left = departures[group]
        if total:
            rates[group] = left / total
            print(f"  {label}: {rates[group]:.1%} ({left:,} of {total:,} customers left)")
        else:
            print(f"  {label}: no records with known churn status")
    if len(rates) >= 2:
        highest = max(rates, key=rates.get)
        lowest = min(rates, key=rates.get)
        gap = (rates[highest] - rates[lowest]) * 100
        if gap:
            print(f"  The highest churn rate was for customers with {groups[highest].lower()}.")
            print(f"  That was {gap:.1f} percentage points above the lowest rate "
                  f"({groups[lowest].lower()}).")
    if excluded:
        print(f"  Excluded {excluded:,} customers with missing partner, dependent, or churn status.")
    print("  These rates describe what happened in the data. Other factors may help explain the gaps.")


def main():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        customers = [
            {field: value.strip() for field, value in row.items()}
            for row in csv.DictReader(source)
        ]
    print_highest_bills(customers)
    print_churn_rates(customers)


if __name__ == "__main__":
    main()
