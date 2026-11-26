"""Summarize monthly bills and observed churn in the telecom customer data."""

import csv
from collections import Counter
from decimal import Decimal
from itertools import product
from pathlib import Path


DATA_FILE = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
BILL_LIMIT = 10
ADD_ONS = {
    "onlineSecurity": "online security",
    "onlineBackup": "online backup",
    "deviceProtection": "device protection",
    "techSupport": "tech support",
    "streamingTV": "streaming TV",
    "streamingMovies": "streaming movies",
}


def services(customer):
    phone_service = customer["phoneService"]
    if phone_service == "Yes":
        phone = {
            "Yes": "phone (multiple lines)",
            "No": "phone (one line)",
        }.get(customer["multipleLines"], "phone (line count unknown)")
    else:
        phone = "no phone service" if phone_service == "No" else "phone service unknown"

    internet_service = customer["internetService"]
    internet = {
        "DSL": "DSL internet",
        "Fiber_optic": "fiber-optic internet",
        "No": "no internet service",
        "?": "internet service unknown",
    }.get(internet_service, internet_service.replace("_", " "))

    active = [label for field, label in ADD_ONS.items() if customer[field] == "Yes"]
    unknown = [label for field, label in ADD_ONS.items() if customer[field] == "?"]
    if unknown:
        active.append("status unknown for " + ", ".join(unknown))
    return ", ".join([phone, internet, *active])


def print_highest_bills(customers):
    billed = [
        (Decimal(customer["MonthlyCharges-"]), customer)
        for customer in customers
        if customer["MonthlyCharges-"] not in ("", "?")
    ]
    billed.sort(key=lambda entry: (-entry[0], entry[1]["customerID"]))

    print(f"Highest monthly bills (top {BILL_LIMIT}, including ties)")
    if billed:
        cutoff = billed[min(BILL_LIMIT, len(billed)) - 1][0]
        for charge, customer in billed:
            if charge < cutoff:
                break
            print(f"  {customer['customerID']} | ${charge:,.2f}/month | {services(customer)}")
    else:
        print("  No known monthly bills.")
    if len(billed) < len(customers):
        print(f"  Customers with unknown monthly bills excluded: {len(customers) - len(billed):,}.")


def print_churn(customers):
    statuses = ("Yes", "No")
    counts = Counter(
        (customer["partner"], customer["dependents"], customer["churn"])
        for customer in customers
        if all(customer[field] in statuses for field in ("partner", "dependents", "churn"))
    )

    def describe(label, groups):
        churned = sum(counts[partner, dependents, "Yes"] for partner, dependents in groups)
        stayed = sum(counts[partner, dependents, "No"] for partner, dependents in groups)
        total = churned + stayed
        result = f"{churned / total:.1%} ({churned:,} of {total:,} left)" if total else "no customers"
        print(f"  {label} | {result}")

    print("\nObserved churn by household (share of customers who left)")
    for partner, dependents in product(statuses, repeat=2):
        describe(f"Partner: {partner}, dependents: {dependents}", [(partner, dependents)])

    print("\nOverall comparisons")
    for status in statuses:
        describe(f"Partner: {status}", [(status, dependents) for dependents in statuses])
    for status in statuses:
        describe(f"Dependents: {status}", [(partner, status) for partner in statuses])

    excluded = len(customers) - sum(counts.values())
    if excluded:
        print(f"  Customers with unknown household or churn status excluded: {excluded:,}.")
    print("  These rates describe the customers in this dataset.")


def main():
    with DATA_FILE.open(encoding="utf-8-sig", newline="") as source:
        customers = list(csv.DictReader(source))
    print_highest_bills(customers)
    print_churn(customers)


if __name__ == "__main__":
    main()
