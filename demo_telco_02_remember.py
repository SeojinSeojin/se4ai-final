"""Report the largest monthly bills and observed churn by household group."""

from collections import Counter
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
    services = []
    if customer["phoneService"] == "Yes":
        lines = {"Yes": "multiple lines", "No": "one line"}
        services.append(f"phone ({lines.get(customer['multipleLines'], 'line count unknown')})")
    elif customer["phoneService"] == "?":
        services.append("phone status unknown")

    internet = customer["internetService"]
    if internet == "?":
        services.append("internet type unknown")
    elif internet != "No":
        services.append(f"{internet.replace('_', ' ')} internet")

    services.extend(label for name, label in ADD_ONS.items() if customer[name] == "Yes")
    unknown = [label for name, label in ADD_ONS.items() if customer[name] == "?"]
    if unknown:
        services.append(f"status unknown for {', '.join(unknown)}")
    return ", ".join(services) or "no listed services"


def print_highest_bills(customers):
    charges = "MonthlyCharges-"
    ranked = sorted(
        (customer for customer in customers if customer[charges] != "?"),
        key=lambda customer: (-customer[charges], customer["customerID"]),
    )
    print(f"Highest monthly bills (top {TOP_CUSTOMERS}, including ties)")
    if not ranked:
        print("  No monthly bills are available.")
        return

    cutoff = ranked[min(len(ranked), TOP_CUSTOMERS) - 1][charges]
    for customer in ranked:
        if customer[charges] < cutoff:
            break
        print(f"  {customer['customerID']}  ${customer[charges]:,.2f}/month"
              f"  |  {describe_services(customer)}")


def print_household_churn(customers):
    counts = Counter(
        (customer["partner"], customer["dependents"], customer["churn"])
        for customer in customers
    )
    print("\nObserved churn by household group")
    rates = {}
    included = 0
    for partner in ("Yes", "No"):
        for dependents in ("Yes", "No"):
            label = f"Partner {partner.lower()}, dependents {dependents.lower()}"
            churned = counts[partner, dependents, "Yes"]
            total = churned + counts[partner, dependents, "No"]
            included += total
            if total:
                rates[partner, dependents] = churned / total
                print(f"  {label:<29} {churned / total:>6.1%} ({churned:,} of {total:,} left)")
            else:
                print(f"  {label:<29} No customers with a recorded churn outcome")

    if len(rates) > 1:
        lowest = min(rates, key=rates.get)
        highest = max(rates, key=rates.get)
        if highest != lowest:
            print(f"  The highest and lowest rates differ by "
                  f"{100 * (rates[highest] - rates[lowest]):.1f} percentage points.")
    if included < len(customers):
        print(f"  Excluded {len(customers) - included:,} records with incomplete household or churn information.")
    print("  These rates describe who left in this dataset and do not establish why they left.")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    customers = [dict(zip(table.names, row)) for row in table.rows]
    print_highest_bills(customers)
    print_household_churn(customers)


if __name__ == "__main__":
    main()
