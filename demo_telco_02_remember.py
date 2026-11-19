"""Report the highest monthly bills and observed churn by household group."""

from collections import Counter
from itertools import product
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
TOP_CUSTOMERS = 10
ADD_ONS = {
    "multipleLines": "multiple phone lines",
    "onlineSecurity": "online security",
    "onlineBackup": "online backup",
    "deviceProtection": "device protection",
    "techSupport": "tech support",
    "streamingTV": "streaming TV",
    "streamingMovies": "streaming movies",
}


def print_highest_bills(rows, columns):
    monthly = columns["MonthlyCharges-"]
    ranked = sorted(
        (row for row in rows if row[monthly] != "?"),
        key=lambda row: row[monthly],
        reverse=True,
    )

    print(f"Highest monthly bills (top {TOP_CUSTOMERS}, including ties)")
    if not ranked:
        print("No monthly charges are available.")
        return

    cutoff = ranked[min(TOP_CUSTOMERS, len(ranked)) - 1][monthly]
    for row in ranked:
        if row[monthly] < cutoff:
            break
        phone = {"Yes": "phone service", "No": "no phone service"}.get(
            row[columns["phoneService"]], "phone service unknown"
        )
        internet = row[columns["internetService"]]
        internet = {"No": "no internet service", "?": "internet service unknown"}.get(
            internet, f"{internet.replace('_', ' ')} internet"
        )
        services = [phone, internet]
        services.extend(label for field, label in ADD_ONS.items()
                        if row[columns[field]] == "Yes")
        unknown = [label for field, label in ADD_ONS.items()
                   if row[columns[field]] == "?"]
        if unknown:
            services.append("unknown status for " + ", ".join(unknown))
        customer = row[columns["customerID"]]
        print(f"  {customer} | ${row[monthly]:,.2f}/month | {', '.join(services)}")


def print_churn(rows, columns):
    totals = Counter()
    churned = Counter()
    excluded = 0
    for row in rows:
        partner = row[columns["partner"]]
        dependents = row[columns["dependents"]]
        churn = row[columns["churn"]]
        if any(value not in ("Yes", "No") for value in (partner, dependents, churn)):
            excluded += 1
            continue
        group = (partner, dependents)
        totals[group] += 1
        churned[group] += churn == "Yes"

    print("\nObserved churn by partner and dependent status")
    print(f"  {'Partner':<9}{'Dependents':<12}{'Customers who left'}")
    rates = {}
    for group in product(("No", "Yes"), repeat=2):
        partner, dependents = group
        left, total = churned[group], totals[group]
        result = "No records"
        if total:
            rates[group] = left / total
            result = f"{left:,} of {total:,} ({rates[group]:.1%})"
        print(f"  {partner:<9}{dependents:<12}{result}")

    neither, both = ("No", "No"), ("Yes", "Yes")
    if neither in rates and both in rates:
        gap = 100 * (rates[neither] - rates[both])
        if gap:
            direction = "higher" if gap > 0 else "lower"
            print(f"  Churn was {abs(gap):.1f} percentage points {direction} for "
                  "customers with neither than for customers with both.")
        else:
            print("  Customers with neither and customers with both had the same churn rate.")
    if excluded:
        print(f"  Excluded {excluded:,} records with unknown household or churn status.")
    print("  These rates describe who left in the dataset. Other factors may explain the differences.")


def main():
    rows = ezr.csv(str(DATA))
    columns = {name: index for index, name in enumerate(next(rows))}
    customers = list(rows)
    print_highest_bills(customers, columns)
    print_churn(customers, columns)


if __name__ == "__main__":
    main()
