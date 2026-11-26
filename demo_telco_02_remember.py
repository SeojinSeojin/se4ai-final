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


def describe_services(customer):
    phone = {
        "Yes": {"Yes": "phone (multiple lines)", "No": "phone (one line)"}.get(
            customer["multipleLines"], "phone (line count unknown)"
        ),
        "No": "no phone service",
    }.get(customer["phoneService"], "phone service unknown")
    internet = {
        "DSL": "DSL internet",
        "Fiber_optic": "fiber-optic internet",
        "No": "no internet service",
    }.get(customer["internetService"], "internet service unknown")
    add_ons = [label for field, label in ADD_ONS.items() if customer[field] == "Yes"]
    unknown = [label for field, label in ADD_ONS.items() if customer[field] == "?"]
    services = [phone, internet, *add_ons]
    if unknown:
        services.append(f"status unknown for {', '.join(unknown)}")
    return ", ".join(services)


def show_highest_bills(customers):
    print(f"Highest monthly bills (top {TOP_CUSTOMERS}, including ties)")
    ranked = sorted(
        (customer for customer in customers if customer[BILL] != "?"),
        key=lambda customer: (-Decimal(customer[BILL]), customer["customerID"]),
    )
    if not ranked:
        print("No monthly bills are recorded.")
        return

    cutoff = Decimal(ranked[min(TOP_CUSTOMERS, len(ranked)) - 1][BILL])
    for customer in ranked:
        bill = Decimal(customer[BILL])
        if bill < cutoff:
            break
        print(f"  {customer['customerID']} | ${bill:,.2f} | {describe_services(customer)}")


def show_churn(customers):
    print("\nChurn by partner and dependent status")
    print("  The rate is the share of customers in each group who left.")
    counts = Counter()
    left = Counter()
    excluded = 0
    for customer in customers:
        partner, dependents, churn = (customer[field] for field in ("partner", "dependents", "churn"))
        if "?" in (partner, dependents, churn):
            excluded += 1
            continue
        group = (partner, dependents)
        counts[group] += 1
        if churn == "Yes":
            left[group] += 1

    groups = {
        ("Yes", "Yes"): "Partner and dependents",
        ("Yes", "No"): "Partner only",
        ("No", "Yes"): "Dependents only",
        ("No", "No"): "Neither a partner nor dependents",
    }
    rates = {}
    for group, label in groups.items():
        total = counts[group]
        if total:
            rates[group] = left[group] / total
            print(f"  {label}: {rates[group]:.1%} ({left[group]:,} of {total:,} left)")
        else:
            print(f"  {label}: no customers with known churn status")

    if len(rates) > 1:
        highest = max(rates, key=rates.get)
        lowest = min(rates, key=rates.get)
        gap = 100 * (rates[highest] - rates[lowest])
        if gap:
            print(f"  The highest rate ({groups[highest].lower()}) was {gap:.1f} percentage points")
            print(f"  above the lowest rate ({groups[lowest].lower()}).")
    if excluded:
        print(f"  Excluded {excluded:,} customers with missing partner, dependent, or churn status.")


def main():
    with DATA.open(encoding="utf-8", newline="") as source:
        customers = list(csv.DictReader(source))
    show_highest_bills(customers)
    show_churn(customers)


if __name__ == "__main__":
    main()
