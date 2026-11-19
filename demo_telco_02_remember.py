"""Identify the highest monthly bills and compare observed churn by household."""

from collections import defaultdict
from itertools import product

import ezr
from demo_telco_01_remember import SERVICES


def main():
    source = ezr.csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    header = next(source)
    customers = [dict(zip(header, row)) for row in source]

    print("1. Which customers pay the highest monthly bills?")
    charge = "MonthlyCharges-"
    billed = sorted(
        (row for row in customers if row[charge] != "?"),
        key=lambda row: row[charge],
        reverse=True,
    )
    if billed:
        cutoff = billed[min(5, len(billed)) - 1][charge]
        print("Top five monthly bills, including any ties at the cutoff.")
        for row in billed:
            if row[charge] < cutoff:
                break
            services = [
                label if row[column] == "Yes"
                else f"Internet ({row[column].replace('_', ' ').lower()})"
                for column, label in SERVICES.items()
                if row[column] == "Yes"
                or (column == "internetService" and row[column] not in ("No", "?"))
            ]
            print(f"  {row['customerID']} pays ${row[charge]:,.2f} per month")
            print(f"    Services recorded: {', '.join(services) or 'None listed'}")
    else:
        print("No monthly bills were recorded.")

    print("\n2. How often did customers with partners and dependents leave?")
    print("These are observed churn rates among customers with known household "
          "status and churn outcomes.")
    groups = defaultdict(ezr.Sym)
    for row in customers:
        if row["churn"] in ("Yes", "No"):
            ezr.add(groups[row["partner"], row["dependents"]], row["churn"])

    rates = {}
    for partner, dependents in product(("Yes", "No"), repeat=2):
        group = groups[partner, dependents]
        label = f"Partner: {partner}, dependents: {dependents}"
        if group.n:
            left = group.has.get("Yes", 0)
            rates[label] = left / group.n
            print(f"  {label} — {rates[label]:.1%} ({left:,} of {group.n:,} left)")
        else:
            print(f"  {label} — no customers with a known churn outcome")

    if len(rates) > 1:
        highest = max(rates, key=rates.get)
        lowest = min(rates, key=rates.get)
        print(f"  The highest and lowest observed rates were "
              f"{100 * (rates[highest] - rates[lowest]):.1f} percentage points apart.")


if __name__ == "__main__":
    main()
