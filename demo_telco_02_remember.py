"""Summarize monthly bills and observed churn in the telco customer data."""

import csv
from collections import Counter
from decimal import Decimal
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
BILL = "MonthlyCharges-"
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
    phone = "phone service unavailable in records"
    if customer["phoneService"] == "No":
        phone = "no phone service"
    elif customer["phoneService"] == "Yes":
        phone = {
            "Yes": "phone with multiple lines",
            "No": "phone with one line",
        }.get(customer["multipleLines"], "phone (line count unknown)")

    internet = {
        "No": "no internet service",
        "DSL": "DSL internet",
        "Fiber_optic": "fiber-optic internet",
    }.get(customer["internetService"], "internet service unavailable in records")

    add_ons = [label for field, label in ADD_ONS.items() if customer[field] == "Yes"]
    unknown = [label for field, label in ADD_ONS.items() if customer[field] == "?"]
    details = [phone, internet, *add_ons]
    if unknown:
        details.append("unrecorded add-ons (" + ", ".join(unknown) + ")")
    return ", ".join(details)


def print_highest_bills(customers):
    billed = [
        (Decimal(customer[BILL]), customer)
        for customer in customers
        if customer[BILL] not in ("?", "")
    ]
    billed.sort(key=lambda entry: (-entry[0], entry[1]["customerID"]))
    print("Which customers pay the highest monthly bills?")
    if not billed:
        print("No monthly bills are recorded.")
        return

    cutoff = billed[min(TOP_CUSTOMERS, len(billed)) - 1][0]
    print(f"Showing the top {min(TOP_CUSTOMERS, len(billed))} customers, including any ties at the cutoff.")
    for amount, customer in billed:
        if amount < cutoff:
            break
        print(f"  {customer['customerID']} | ${amount:,.2f}/month | {services(customer)}")

    if len(billed) < len(customers):
        print(f"  {len(customers) - len(billed):,} customers had no recorded monthly bill.")


def print_churn(customers):
    labels = {
        ("Yes", "Yes"): "Partner and dependents",
        ("Yes", "No"): "Partner, no dependents",
        ("No", "Yes"): "No partner, with dependents",
        ("No", "No"): "No partner or dependents",
    }
    totals = Counter()
    churned = Counter()
    excluded = 0
    for customer in customers:
        group = (customer["partner"], customer["dependents"])
        outcome = customer["churn"]
        if group not in labels or outcome not in ("Yes", "No"):
            excluded += 1
            continue
        totals[group] += 1
        if outcome == "Yes":
            churned[group] += 1

    print("\nHow does churn differ by partner and dependent status?")
    rates = {}
    for group, label in labels.items():
        if totals[group]:
            rate = churned[group] / totals[group]
            rates[group] = rate
            print(f"  {label:<28} {rate:5.1%} ({churned[group]:,} of {totals[group]:,} customers left)")
        else:
            print(f"  {label:<28} No customers with a known churn outcome")

    if excluded:
        print(f"  Excluded {excluded:,} customers with missing or unrecognized status or churn values.")

    if len(set(rates.values())) > 1:
        highest = max(rates, key=rates.get)
        lowest = min(rates, key=rates.get)
        gap = (rates[highest] - rates[lowest]) * 100
        print(
            f"  Highest observed churn: {labels[highest].lower()} ({rates[highest]:.1%}). "
            f"Lowest: {labels[lowest].lower()} ({rates[lowest]:.1%}), "
            f"a gap of {gap:.1f} percentage points."
        )
    print("  These are past churn rates. Other differences between the groups may help explain the gap.")


def main():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        customers = list(csv.DictReader(source))
    print_highest_bills(customers)
    print_churn(customers)


if __name__ == "__main__":
    main()
