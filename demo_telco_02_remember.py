"""Summarize monthly bills and observed churn in the telco customer data."""

import csv
from decimal import Decimal
from pathlib import Path


DATA_PATH = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
TOP_CUSTOMERS = 10
MONTHLY_CHARGES = "MonthlyCharges-"
INTERNET_ADD_ONS = {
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
    if customer["multipleLines"] == "Yes":
        phone += " (multiple lines)"

    internet = {
        "DSL": "DSL internet",
        "Fiber_optic": "fiber-optic internet",
        "No": "no internet",
    }.get(customer["internetService"], "internet service unknown")
    add_ons = [
        label for column, label in INTERNET_ADD_ONS.items()
        if customer[column] == "Yes"
    ]
    if add_ons:
        internet += " with " + ", ".join(add_ons)
    return f"{phone}, {internet}"


def print_highest_bills(customers):
    bills = [
        (Decimal(customer[MONTHLY_CHARGES]), customer)
        for customer in customers
        if customer[MONTHLY_CHARGES].strip() not in ("", "?")
    ]
    bills.sort(key=lambda bill: (-bill[0], bill[1]["customerID"]))

    print("Which customers have the highest monthly bills?")
    print(f"Top {TOP_CUSTOMERS} by monthly bill, including ties at the cutoff.")
    print("The ranking covers all customer records with a known monthly bill.")
    if not bills:
        print("No monthly bills are available.")
        return

    cutoff = bills[min(TOP_CUSTOMERS, len(bills)) - 1][0]
    for amount, customer in bills:
        if amount < cutoff:
            break
        print(f"  {customer['customerID']} — ${amount:,.2f}/month — "
              f"{describe_services(customer)}")


def print_churn(customers):
    groups = {
        ("Yes", "Yes"): "Partner and dependents",
        ("Yes", "No"): "Partner only",
        ("No", "Yes"): "Dependents only",
        ("No", "No"): "Neither partner nor dependents",
    }
    totals = dict.fromkeys(groups, 0)
    departures = dict.fromkeys(groups, 0)
    skipped = 0
    for customer in customers:
        group = (customer["partner"], customer["dependents"])
        churn = customer["churn"]
        if group not in groups or churn not in ("Yes", "No"):
            skipped += 1
            continue
        totals[group] += 1
        departures[group] += churn == "Yes"

    print("\nHow does churn differ by partner and dependent status?")
    for group, label in groups.items():
        total = totals[group]
        left = departures[group]
        result = (
            f"{left:,} of {total:,} customers left ({left / total:.1%})"
            if total else "no customer records with known churn status"
        )
        print(f"  {label}: {result}")

    rates = {group: departures[group] / total for group, total in totals.items() if total}
    if len(rates) > 1:
        highest = max(rates, key=rates.get)
        lowest = min(rates, key=rates.get)
        gap = (rates[highest] - rates[lowest]) * 100
        if gap:
            print(f"Churn was highest among customers with {groups[highest].lower()} "
                  f"and lowest among customers with {groups[lowest].lower()}, "
                  f"a gap of {gap:.1f} percentage points.")
    if skipped:
        print(f"Excluded {skipped:,} records missing partner, dependent, or churn status.")
    print("These rates describe who left in this dataset. The comparison alone "
          "cannot tell us why customers left.")


def main():
    with DATA_PATH.open(encoding="utf-8-sig", newline="") as source:
        customers = list(csv.DictReader(source))
    print_highest_bills(customers)
    print_churn(customers)


if __name__ == "__main__":
    main()
