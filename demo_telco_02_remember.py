"""Report the largest monthly bills and observed churn by household group."""

from collections import Counter
from itertools import product
from pathlib import Path

import ezr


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
    phone = {"Yes": "phone", "No": "no phone"}.get(
        customer["phoneService"], "phone status unknown"
    )
    if customer["multipleLines"] == "Yes":
        phone += " (multiple lines)"
    internet = {
        "DSL": "DSL internet",
        "Fiber_optic": "fiber-optic internet",
        "No": "no internet",
    }.get(customer["internetService"], "internet type unknown")
    services = [phone, internet]
    services.extend(label for field, label in ADD_ONS.items() if customer[field] == "Yes")
    return ", ".join(services)


def report_bills(customers):
    billed = [row for row in customers if row["MonthlyCharges-"] != "?"]
    billed.sort(key=lambda row: (-row["MonthlyCharges-"], row["customerID"]))
    print(f"Highest monthly bills (top {TOP_CUSTOMERS}, including ties)")
    if not billed:
        print("No monthly charges are available.")
        return

    cutoff = billed[min(TOP_CUSTOMERS, len(billed)) - 1]["MonthlyCharges-"]
    print(f"{'Customer ID':<14} {'Monthly bill':>12}  Services")
    for customer in billed:
        charge = customer["MonthlyCharges-"]
        if charge < cutoff:
            break
        print(f"{customer['customerID']:<14} {f'${charge:,.2f}':>12}  {describe_services(customer)}")


def report_churn(customers):
    counts = Counter((row["partner"], row["dependents"], row["churn"]) for row in customers)
    groups = {}
    for partner, dependents in product(("Yes", "No"), repeat=2):
        churned = counts[partner, dependents, "Yes"]
        groups[partner, dependents] = churned, churned + counts[partner, dependents, "No"]

    print("\nObserved churn by partner and dependent status")
    print(f"{'Partner':<9} {'Dependents':<12} {'Churned':>8} {'Customers':>10} {'Churn rate':>11}")
    rates = {}
    for (partner, dependents), (churned, total) in groups.items():
        rate = "n/a"
        if total:
            rates[partner, dependents] = churned / total
            rate = f"{churned / total:.1%}"
        print(f"{partner:<9} {dependents:<12} {churned:>8,} {total:>10,} {rate:>11}")

    if len(rates) == 4:
        both, neither = rates["Yes", "Yes"], rates["No", "No"]
        print(f"\n{both:.1%} of customers with both a partner and dependents churned, "
              f"compared with {neither:.1%} of customers with neither.")
        for partner in ("Yes", "No"):
            with_dependents, without_dependents = rates[partner, "Yes"], rates[partner, "No"]
            description = "with a partner" if partner == "Yes" else "without a partner"
            print(f"Among customers {description}, churn was {with_dependents:.1%} with "
                  f"dependents and {without_dependents:.1%} without dependents.")

    excluded = len(customers) - sum(total for _, total in groups.values())
    if excluded:
        print(f"The table excludes {excluded:,} customers with unknown household or churn status.")


def main():
    rows = ezr.csv(str(DATA))
    headers = next(rows)
    customers = [dict(zip(headers, row, strict=True)) for row in rows]
    report_bills(customers)
    report_churn(customers)


if __name__ == "__main__":
    main()
