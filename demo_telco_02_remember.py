"""Show the highest monthly bills and observed churn by household group."""

from collections import defaultdict
from itertools import product

import ezr

from demo_telco_01_remember import DATA, SERVICES


TOP_CUSTOMERS = 5


def main():
    source = ezr.csv(str(DATA))
    columns = {name: index for index, name in enumerate(next(source))}
    customers = []
    groups = defaultdict(list)
    for row in source:
        bill = row[columns["MonthlyCharges-"]]
        if bill != "?":
            customers.append((bill, row))
        household = row[columns["partner"]], row[columns["dependents"]]
        churn = row[columns["churn"]]
        if all(value in ("Yes", "No") for value in (*household, churn)):
            groups[household].append(churn == "Yes")

    print("Which customers have the highest monthly bills?")
    customers.sort(key=lambda customer: customer[0], reverse=True)
    if customers:
        cutoff = customers[min(TOP_CUSTOMERS, len(customers)) - 1][0]
        print(f"Up to {TOP_CUSTOMERS} highest bills, including any ties at the cutoff.")
        for bill, row in customers:
            if bill < cutoff:
                break
            services = []
            for name, label in SERVICES.items():
                value = row[columns[name]]
                if value == "Yes":
                    services.append(label)
                elif name == "internetService" and value not in ("No", "?"):
                    services.append(f"{value.replace('_', ' ')} internet")
            print(f"  {row[columns['customerID']]} — ${bill:,.2f}/month — "
                  + (", ".join(services) or "no active services recorded"))
    else:
        print("  No monthly bills recorded.")

    print("\nHow often did customers with partners and dependents leave?")
    rates = {}
    for partner, dependents in product(("Yes", "No"), repeat=2):
        outcomes = groups[partner, dependents]
        label = f"Partner: {partner}, dependents: {dependents}"
        if outcomes:
            left, total = sum(outcomes), len(outcomes)
            rates[partner, dependents] = left / total
            print(f"  {label} — {rates[partner, dependents]:.1%} left "
                  f"({left:,} of {total:,})")
        else:
            print(f"  {label} — no customers with a recorded churn outcome")

    if len(rates) == 4:
        gap = 100 * (rates["No", "No"] - rates["Yes", "Yes"])
        if gap:
            direction = "higher" if gap > 0 else "lower"
            print(f"Customers with neither had a churn rate {abs(gap):.1f} percentage "
                  f"points {direction} than customers with both.")
        else:
            print("Customers with neither and customers with both had the same churn rate.")
    print("These rates describe who left in the supplied records.")


if __name__ == "__main__":
    main()
