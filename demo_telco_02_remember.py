"""Report the highest monthly bills and observed churn by household group."""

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


def report_bills(customers):
    print(f"Highest monthly bills (top {TOP_CUSTOMERS}, including ties)")
    ranked = sorted(
        (customer for customer in customers if customer["MonthlyCharges-"] != "?"),
        key=lambda customer: (-customer["MonthlyCharges-"], customer["customerID"]),
    )
    if not ranked:
        print("No monthly charges are recorded.")
        return

    cutoff = ranked[min(TOP_CUSTOMERS, len(ranked)) - 1]["MonthlyCharges-"]
    for customer in ranked:
        monthly = customer["MonthlyCharges-"]
        if monthly < cutoff:
            break
        phone = {"Yes": "One phone line", "No": "No phone service"}.get(
            customer["phoneService"], "Phone service unknown"
        )
        if customer["phoneService"] == "Yes":
            phone = {
                "Yes": "Multiple phone lines",
                "?": "Phone service, line count unknown",
            }.get(customer["multipleLines"], phone)
        internet = {
            "Fiber_optic": "Fiber optic internet",
            "DSL": "DSL internet",
            "No": "No internet service",
            "?": "Internet service unknown",
        }[customer["internetService"]]
        add_ons = [label for field, label in ADD_ONS.items() if customer[field] == "Yes"]
        unknown = [label for field, label in ADD_ONS.items() if customer[field] == "?"]
        services = [phone, internet, *add_ons]
        if unknown:
            services.append("unknown add-on status for " + ", ".join(unknown))
        print(f"  {customer['customerID']}  ${monthly:,.2f}  |  {', '.join(services)}")

    missing = len(customers) - len(ranked)
    if missing:
        print(f"  Monthly charges were missing for {missing:,} customers.")


def report_churn(customers):
    print("\nObserved churn by partner and dependent status")
    counts = Counter(
        (customer["partner"], customer["dependents"], customer["churn"])
        for customer in customers
    )
    rates = []
    included = 0
    for partner, dependents in product(("Yes", "No"), repeat=2):
        group = f"{'With' if partner == 'Yes' else 'Without'} a partner and "
        group += f"{'with' if dependents == 'Yes' else 'without'} dependents"
        left = counts[partner, dependents, "Yes"]
        total = left + counts[partner, dependents, "No"]
        included += total
        if total:
            rate = left / total
            rates.append((rate, group))
            print(f"  {group}: {left:,} of {total:,} left ({rate:.1%})")
        else:
            print(f"  {group}: no customers with a known churn outcome")

    if len(rates) > 1:
        lowest, low_group = min(rates)
        highest, high_group = max(rates)
        if highest == lowest:
            print("  The observed churn rate was the same across the groups shown.")
        else:
            print(f"  Churn was highest among customers {high_group.lower()} and lowest")
            print(f"  among customers {low_group.lower()}, a gap of "
                  f"{100 * (highest - lowest):.1f} percentage points.")
    if included < len(customers):
        print(f"  Excluded {len(customers) - included:,} customers with missing household "
              "information or churn status.")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    customers = [dict(zip(table.names, row)) for row in table.rows]
    report_bills(customers)
    report_churn(customers)


if __name__ == "__main__":
    main()
