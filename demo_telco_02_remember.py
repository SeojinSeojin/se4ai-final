"""Answer two customer-retention questions using the Telco churn CSV."""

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


def describe_services(customer):
    phone = {
        "Yes": "home phone",
        "No": "no home phone",
    }.get(customer["phoneService"], "phone service unknown")
    if customer["multipleLines"] == "Yes":
        phone += " (multiple lines)"

    internet = {
        "Fiber_optic": "fiber-optic internet",
        "DSL": "DSL internet",
        "No": "no internet",
    }.get(customer["internetService"], "internet service unknown")
    add_ons = [label for field, label in ADD_ONS.items() if customer[field] == "Yes"]
    return ", ".join([phone, internet, *add_ons])


def print_highest_bills(customers):
    # The trailing "-" describes the goal. This question asks for the highest bills.
    bills = [
        (Decimal(customer["MonthlyCharges-"]), customer)
        for customer in customers
        if customer["MonthlyCharges-"].strip() not in {"", "?"}
    ]
    bills.sort(key=lambda bill: (-bill[0], bill[1]["customerID"]))

    print("Which customers pay the highest monthly bills?")
    if not bills:
        print("No monthly charges were recorded.")
        return

    cutoff = bills[min(TOP_CUSTOMERS, len(bills)) - 1][0]
    print(f"Top {min(TOP_CUSTOMERS, len(bills))} by monthly bill, including ties at the cutoff.")
    for amount, customer in bills:
        if amount < cutoff:
            break
        print(f"  {customer['customerID']}  ${amount:,.2f}/month  |  {describe_services(customer)}")

    missing = len(customers) - len(bills)
    if missing:
        print(f"Excluded {missing:,} customers with missing monthly charges.")


def print_churn_by_household(customers):
    totals = Counter()
    churned = Counter()
    for customer in customers:
        group = customer["partner"], customer["dependents"]
        outcome = customer["churn"]
        if set(group) <= {"Yes", "No"} and outcome in {"Yes", "No"}:
            totals[group] += 1
            churned[group] += outcome == "Yes"

    print("\nHow does churn differ by partner and dependent status?")
    print("Churn rate is the share of customers in each group who left.")
    print(f"  {'Partner':<9}{'Dependents':<12}{'Left':>7}{'Customers':>12}{'Churn rate':>13}")
    rates = {}
    for partner in ("No", "Yes"):
        for dependents in ("No", "Yes"):
            group = partner, dependents
            count = totals[group]
            rate_label = "—"
            if count:
                rates[group] = churned[group] / count
                rate_label = f"{rates[group]:.1%}"
            print(
                f"  {partner:<9}{dependents:<12}{churned[group]:>7,}"
                f"{count:>12,}{rate_label:>13}"
            )

    for partner, label in (("No", "without"), ("Yes", "with")):
        without = (partner, "No")
        with_dependents = (partner, "Yes")
        if without in rates and with_dependents in rates:
            difference = 100 * (rates[without] - rates[with_dependents])
            if difference:
                direction = "lower" if difference > 0 else "higher"
                print(
                    f"Among customers {label} a partner, churn was {abs(difference):.1f} "
                    f"percentage points {direction} for those with dependents."
                )
            else:
                print(f"Among customers {label} a partner, both groups had the same churn rate.")

    excluded = len(customers) - sum(totals.values())
    if excluded:
        print(f"Excluded {excluded:,} customers with missing household or churn information.")


def main():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        customers = list(csv.DictReader(source))
    print_highest_bills(customers)
    print_churn_by_household(customers)


if __name__ == "__main__":
    main()
