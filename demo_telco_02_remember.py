"""Summarize monthly bills and observed churn in the Telco customer data."""

from collections import Counter
from itertools import product
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
TOP_CUSTOMERS = 5
INTERNET_ADD_ONS = {
    "onlineSecurity": "online security",
    "onlineBackup": "online backup",
    "deviceProtection": "device protection",
    "techSupport": "tech support",
    "streamingTV": "streaming TV",
    "streamingMovies": "streaming movies",
}


def describe_services(row, columns):
    phone = row[columns["phoneService"]]
    lines = row[columns["multipleLines"]]
    phone_service = {
        "Yes": {"Yes": "phone (multiple lines)", "No": "phone (one line)"}.get(
            lines, "phone (line count unknown)"
        ),
        "No": "no phone service",
    }.get(phone, "phone service unknown")

    internet = row[columns["internetService"]]
    internet_service = {
        "No": "no internet service",
        "?": "internet service unknown",
    }.get(internet, f"{internet.replace('_', ' ')} internet")
    add_ons = [
        label for name, label in INTERNET_ADD_ONS.items() if row[columns[name]] == "Yes"
    ]
    unknown_add_ons = [
        label for name, label in INTERNET_ADD_ONS.items() if row[columns[name]] == "?"
    ]
    services = [phone_service, internet_service, *add_ons]
    if unknown_add_ons:
        services.append("status unknown for " + ", ".join(unknown_add_ons))
    return ", ".join(services)


def print_highest_bills(rows, columns):
    charge = columns["MonthlyCharges-"]
    customer = columns["customerID"]
    ranked = sorted(
        (row for row in rows if row[charge] != "?"),
        key=lambda row: (-row[charge], row[customer]),
    )

    print(f"Highest monthly bills (top {TOP_CUSTOMERS}, including ties)")
    if not ranked:
        print("No monthly bills are recorded.")
        return

    cutoff = ranked[min(TOP_CUSTOMERS, len(ranked)) - 1][charge]
    for row in ranked:
        if row[charge] < cutoff:
            break
        print(f"  {row[customer]} | ${row[charge]:,.2f}/month | {describe_services(row, columns)}")


def print_churn(rows, columns):
    partner, dependents, churn = (columns[name] for name in ("partner", "dependents", "churn"))
    groups = list(product(("No", "Yes"), repeat=2))
    totals = Counter()
    left = Counter()
    excluded = 0
    for row in rows:
        group = (row[partner], row[dependents])
        outcome = row[churn]
        if group not in groups or outcome not in ("Yes", "No"):
            excluded += 1
            continue
        totals[group] += 1
        left[group] += outcome == "Yes"

    print("\nChurn by partner and dependent status")
    print(f"  {'Partner':<9}{'Dependents':<12}{'Customers who left':>20}")
    rates = {}
    for group in groups:
        if totals[group]:
            rates[group] = left[group] / totals[group]
            result = f"{left[group]:,} of {totals[group]:,} ({rates[group]:.1%})"
        else:
            result = "No records"
        print(f"  {group[0]:<9}{group[1]:<12}{result:>20}")

    if len(rates) >= 2:
        highest = max(rates, key=rates.get)
        lowest = min(rates, key=rates.get)
        gap = 100 * (rates[highest] - rates[lowest])
        if gap:
            labels = {
                ("No", "No"): "customers with neither a partner nor dependents",
                ("No", "Yes"): "customers with dependents only",
                ("Yes", "No"): "customers with a partner only",
                ("Yes", "Yes"): "customers with both a partner and dependents",
            }
            print(
                f"  Churn was highest among {labels[highest]} and lowest among "
                f"{labels[lowest]}, a gap of {gap:.1f} percentage points."
            )
        else:
            print("  All groups with records had the same churn rate.")
    if excluded:
        print(f"  Excluded {excluded:,} records with unknown group or churn status.")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    columns = {column.txt: index for index, column in table.cols.items()}
    print_highest_bills(table.rows, columns)
    print_churn(table.rows, columns)


if __name__ == "__main__":
    main()
