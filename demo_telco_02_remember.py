"""Report monthly charges and observed churn in the telco customer data."""

import csv
from decimal import Decimal
from itertools import groupby
from pathlib import Path


DATA_PATH = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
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
        "Yes": "phone service",
        "No": "no phone service",
    }.get(customer["phoneService"], "phone service unknown")
    if customer["phoneService"] == "Yes":
        lines = {"Yes": "multiple lines", "No": "one line"}
        phone += f" ({lines.get(customer['multipleLines'], 'line count unknown')})"

    internet = {
        "DSL": "DSL internet",
        "Fiber_optic": "fiber-optic internet",
        "No": "no internet service",
    }.get(customer["internetService"], "internet service unknown")
    active = [label for column, label in ADD_ONS.items() if customer[column] == "Yes"]
    unknown = [label for column, label in ADD_ONS.items() if customer[column] == "?"]
    details = [phone, internet]
    if active:
        details.append("add-ons: " + ", ".join(active))
    if unknown:
        details.append("unknown add-ons: " + ", ".join(unknown))
    return "; ".join(details)


def print_highest_bills(customers):
    print("Which customers have the highest monthly bills?")
    print(f"Top {TOP_CUSTOMERS} customers by monthly charge, including ties at the cutoff.")
    billed = [
        (Decimal(customer["MonthlyCharges-"]), customer)
        for customer in customers
        if customer["MonthlyCharges-"] not in {"?", ""}
    ]
    billed.sort(key=lambda entry: (-entry[0], entry[1]["customerID"]))
    shown = 0
    for charge, tied_customers in groupby(billed, key=lambda entry: entry[0]):
        if shown >= TOP_CUSTOMERS:
            break
        for _, customer in tied_customers:
            print(f"  {customer['customerID']}  ${charge:,.2f}/month  {services(customer)}")
            shown += 1
    if not billed:
        print("  No monthly charges are available.")
    missing = len(customers) - len(billed)
    if missing:
        print(f"  Skipped {missing:,} customers with missing monthly charges.")


def print_churn(customers):
    print("\nHow does churn differ by partner and dependent status?")
    print("Observed churn is the share of customers recorded as having left.")
    groups = {(partner, dependents): [0, 0]
              for partner in ("Yes", "No") for dependents in ("Yes", "No")}
    excluded = 0
    for customer in customers:
        group = (customer["partner"], customer["dependents"])
        churn = customer["churn"]
        if group not in groups or churn not in {"Yes", "No"}:
            excluded += 1
            continue
        groups[group][0] += churn == "Yes"
        groups[group][1] += 1

    print(f"  {'Partner':<9}{'Dependents':<12}{'Left / total':>17}{'Churn rate':>13}")
    rates = {}
    for (partner, dependents), (left, total) in groups.items():
        counts = f"{left:,} / {total:,}"
        rate = "n/a"
        if total:
            rates[partner, dependents] = 100 * left / total
            rate = f"{rates[partner, dependents]:.1f}%"
        print(f"  {partner:<9}{dependents:<12}{counts:>17}{rate:>13}")

    if excluded:
        print(f"  Skipped {excluded:,} customers with missing or unrecognized group or churn values.")

    for partner in ("Yes", "No"):
        if (partner, "Yes") in rates and (partner, "No") in rates:
            gap = rates[partner, "No"] - rates[partner, "Yes"]
            label = "with a partner" if partner == "Yes" else "without a partner"
            direction = "lower" if gap >= 0 else "higher"
            print(f"  Among customers {label}, churn was {abs(gap):.1f} percentage "
                  f"points {direction} for those with dependents.")
    print("  These figures describe past churn. Other customer differences may explain the gaps.")


def main():
    with DATA_PATH.open(encoding="utf-8-sig", newline="") as csv_file:
        customers = list(csv.DictReader(csv_file))
    print_highest_bills(customers)
    print_churn(customers)


if __name__ == "__main__":
    main()
