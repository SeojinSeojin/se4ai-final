from collections import Counter
from itertools import product
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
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
        "Yes": {"Yes": "multiple phone lines", "No": "one phone line"}.get(
            customer["multipleLines"], "phone service (line count unknown)"
        ),
        "No": "no phone service",
    }.get(customer["phoneService"], "phone service unknown")
    internet = {
        "No": "no internet service",
        "DSL": "DSL internet",
        "Fiber_optic": "fiber-optic internet",
    }.get(customer["internetService"], "internet service unknown")
    active = [label for column, label in ADD_ONS.items() if customer[column] == "Yes"]
    unknown = [label for column, label in ADD_ONS.items() if customer[column] == "?"]
    if unknown:
        active.append("unknown status for " + ", ".join(unknown))
    return ", ".join([phone, internet, *active])


def report_bills(customers):
    ranked = sorted(
        (customer for customer in customers if customer["MonthlyCharges"] != "?"),
        key=lambda customer: (-customer["MonthlyCharges"], customer["customerID"]),
    )
    print("Customers with the highest monthly bills")
    print("Up to 10 highest-paying customers, plus anyone tied at the cutoff.")
    if ranked:
        cutoff = ranked[min(10, len(ranked)) - 1]["MonthlyCharges"]
        for customer in ranked:
            bill = customer["MonthlyCharges"]
            if bill < cutoff:
                break
            contract = customer["contract"].replace("_", " ").lower()
            contract = "contract unknown" if contract == "?" else f"{contract} contract"
            print(f"  {customer['customerID']}  ${bill:,.2f}/month  {services(customer)} ({contract})")
    else:
        print("  No known monthly bills.")
    if missing := len(customers) - len(ranked):
        print(f"  Excluded {missing:,} customers with unknown monthly bills.")


def report_churn(customers):
    groups = list(product(("Yes", "No"), repeat=2))
    counts = Counter()
    excluded = 0
    for customer in customers:
        group = (customer["partner"], customer["dependents"])
        churn = customer["churn"]
        if group in groups and churn in ("Yes", "No"):
            counts[group, churn] += 1
        else:
            excluded += 1

    print("\nHow often customers left, by partner and dependent status")
    rates = {}
    for partner, dependents in groups:
        group = (partner, dependents)
        left = counts[group, "Yes"]
        total = left + counts[group, "No"]
        label = f"Partner {partner.lower()}, dependents {dependents.lower()}"
        if total:
            rates[label] = left / total
            print(f"  {label:<29} {left:,} of {total:,} left ({rates[label]:.1%})")
        else:
            print(f"  {label:<29} No customers with a known outcome")

    if len(rates) > 1:
        highest = max(rates, key=rates.get)
        lowest = min(rates, key=rates.get)
        gap = 100 * (rates[highest] - rates[lowest])
        print(f"  The highest and lowest rates are {gap:.1f} percentage points apart "
              f"({highest.lower()} and {lowest.lower()}, respectively).")
    if excluded:
        print(f"  Excluded {excluded:,} customers with unknown household status or churn.")
    print("  These figures describe observed churn in this dataset. Other customer differences may contribute to the gap.")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    columns = {name.rstrip("+-"): index for index, name in enumerate(table.names)
               if not name.endswith("X")}
    customers = [{name: row[index] for name, index in columns.items()} for row in table.rows]
    report_bills(customers)
    report_churn(customers)


if __name__ == "__main__":
    main()
