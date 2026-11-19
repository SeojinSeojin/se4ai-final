"""Summarize monthly bills and observed churn in the telco customer data."""

import csv
from decimal import Decimal
from itertools import product
from pathlib import Path


DATA_FILE = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
TOP_CUSTOMERS = 5
ADD_ONS = {
    "onlineSecurity": "online security",
    "onlineBackup": "online backup",
    "deviceProtection": "device protection",
    "techSupport": "tech support",
    "streamingTV": "streaming TV",
    "streamingMovies": "streaming movies",
}


def describe_services(customer):
    phone = {"Yes": "phone service", "No": "no phone service"}.get(
        customer["phoneService"], "phone service unknown"
    )
    if customer["phoneService"] == "Yes":
        lines = {"Yes": "multiple lines", "No": "single line"}.get(
            customer["multipleLines"], "number of lines unknown"
        )
        phone = f"{phone} ({lines})"

    internet = customer["internetService"]
    internet = {
        "No": "no internet service",
        "DSL": "DSL internet",
        "Fiber_optic": "fiber-optic internet",
        "?": "internet service unknown",
        "": "internet service unknown",
    }.get(internet, internet.replace("_", " "))
    services = [phone, internet]
    services.extend(label for column, label in ADD_ONS.items() if customer[column] == "Yes")
    unknown_add_ons = [
        label for column, label in ADD_ONS.items() if customer[column] in {"?", ""}
    ]
    if unknown_add_ons:
        services.append(f"status unknown for {', '.join(unknown_add_ons)}")
    return ", ".join(services)


def print_highest_bills(customers):
    bills = [
        (Decimal(customer["MonthlyCharges-"]), customer)
        for customer in customers
        if customer["MonthlyCharges-"] not in {"?", ""}
    ]
    bills.sort(key=lambda entry: (-entry[0], entry[1]["customerID"]))

    print(f"Highest monthly bills (top {TOP_CUSTOMERS} customers, including ties)")
    if not bills:
        print("No monthly bills were recorded.")
        return
    cutoff = bills[min(TOP_CUSTOMERS, len(bills)) - 1][0]
    for charge, customer in bills:
        if charge < cutoff:
            break
        print(f"  {customer['customerID']} pays ${charge:,.2f} per month")
        print(f"    Services: {describe_services(customer)}")


def print_churn_by_household(customers):
    groups = {pair: [0, 0] for pair in product(("Yes", "No"), repeat=2)}
    excluded = 0
    for customer in customers:
        pair = customer["partner"], customer["dependents"]
        churn = customer["churn"]
        if pair not in groups or churn not in {"Yes", "No"}:
            excluded += 1
            continue
        counts = groups[pair]
        counts[0] += churn == "Yes"
        counts[1] += 1

    print("\nShare of customers who left, by partner and dependent status")
    rates = []
    for (partner, dependents), (left, total) in groups.items():
        label = f"Partner: {partner}, dependents: {dependents}"
        if not total:
            print(f"  {label} — no customers with known churn status")
            continue
        rate = left / total
        rates.append((rate, label))
        print(f"  {label} — {left:,} of {total:,} left ({rate:.1%})")

    if len(rates) > 1:
        highest, highest_label = max(rates)
        lowest, lowest_label = min(rates)
        if highest > lowest:
            print(f"  Highest: {highest_label}. Lowest: {lowest_label}.")
            print(f"  The gap was {(highest - lowest) * 100:.1f} percentage points.")
        else:
            print("  All groups with known churn status had the same rate.")
    if excluded:
        print(f"  Excluded {excluded:,} customers with missing or unrecognized status.")
    print("  These are observed rates for each group in this dataset.")


def main():
    with DATA_FILE.open(encoding="utf-8-sig", newline="") as source:
        customers = [
            {column: value.strip() for column, value in row.items()}
            for row in csv.DictReader(source)
        ]

    print_highest_bills(customers)
    print_churn_by_household(customers)


if __name__ == "__main__":
    main()
