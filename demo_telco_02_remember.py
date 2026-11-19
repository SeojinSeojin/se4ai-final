"""Summarize monthly bills and observed churn in the telco customer data."""

import csv
from collections import Counter
from decimal import Decimal
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
TOP_CUSTOMERS = 10
ADD_ONS = {
    "onlineSecurity": "online security",
    "onlineBackup": "online backup",
    "deviceProtection": "device protection",
    "techSupport": "tech support",
    "streamingTV": "streaming TV",
    "streamingMovies": "streaming movies",
}


def services(customer):
    phone = {
        "Yes": "Phone service",
        "No": "no phone service",
    }.get(customer["phoneService"], "phone service unknown")
    lines = {"Yes": "multiple lines", "No": "one line"}.get(customer["multipleLines"])
    if customer["phoneService"] == "Yes":
        phone += f" ({lines or 'line count unknown'})"

    internet = {
        "DSL": "DSL internet",
        "Fiber_optic": "fiber-optic internet",
        "No": "no internet service",
    }.get(customer["internetService"], "internet service unknown")
    active = [label for field, label in ADD_ONS.items() if customer[field] == "Yes"]
    unknown = [label for field, label in ADD_ONS.items() if customer[field] in ("?", "")]
    add_ons = ", ".join(active) or "none recorded"
    description = f"{phone}, {internet}. Add-ons: {add_ons}."
    if unknown:
        description += f" Unknown add-on status: {', '.join(unknown)}."
    return description


def print_highest_bills(customers):
    billed = [
        (Decimal(customer["MonthlyCharges-"]), customer)
        for customer in customers
        if customer["MonthlyCharges-"] not in ("?", "")
    ]
    billed.sort(key=lambda pair: (-pair[0], pair[1]["customerID"]))

    print("Which customers have the highest monthly bills?")
    if not billed:
        print("No monthly bills were recorded.")
        return

    cutoff = billed[min(TOP_CUSTOMERS, len(billed)) - 1][0]
    print(f"Showing the top {min(TOP_CUSTOMERS, len(billed))} customers, including ties at the cutoff.")
    for bill, customer in billed:
        if bill < cutoff:
            break
        print(f"  {customer['customerID']} | ${bill:,.2f}/month | {services(customer)}")


def print_churn(customers):
    counts = Counter(
        (customer["partner"], customer["dependents"], customer["churn"])
        for customer in customers
    )
    included = 0
    print("\nHow does churn differ by partner and dependent status?")
    for partner in ("Yes", "No"):
        for dependents in ("Yes", "No"):
            churned = counts[partner, dependents, "Yes"]
            total = churned + counts[partner, dependents, "No"]
            included += total
            rate = f"{churned / total:.1%} churned ({churned:,} of {total:,})" if total else "no usable records"
            print(f"  Partner: {partner} | Dependents: {dependents} | {rate}")
    if included < len(customers):
        print(f"Excluded {len(customers) - included:,} customers with missing or unrecognized status.")
    print("These rates describe what happened in this dataset. Other factors may contribute to the differences.")


def main():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        customers = list(csv.DictReader(source))
    print_highest_bills(customers)
    print_churn(customers)


if __name__ == "__main__":
    main()
