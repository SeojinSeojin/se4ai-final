"""Show the highest monthly bills and recorded churn by household group."""

import csv
from collections import Counter
from decimal import Decimal
from itertools import product

from demo_telco_01_remember import DATA, MISSING, SERVICES, label


def highest_bills(customers, limit=10):
    bills = []
    for row in customers:
        charge = row["MonthlyCharges-"].strip()
        if charge not in MISSING:
            bills.append((Decimal(charge), row["customerID"], row))
    bills.sort(key=lambda bill: (-bill[0], bill[1]))

    print("Who pays the highest monthly bills, and what services do they have?")
    if not bills:
        print("No monthly bills were recorded.")
        return

    print(f"Top {min(limit, len(bills))} customers by monthly bill, including any cutoff ties.")
    cutoff = bills[min(limit, len(bills)) - 1][0]
    for charge, customer_id, row in bills:
        if charge < cutoff:
            break
        services = [
            name for field, name in SERVICES.items() if row[field] == "Yes"
        ]
        internet = row["internetService"]
        if internet not in MISSING | {"No"}:
            services.append(f"{label(internet)} internet")
        unknown = [name for field, name in SERVICES.items() if row[field] in MISSING]
        details = ", ".join(services) or "No active services listed"
        if unknown:
            details += f" (Unknown status for {', '.join(unknown)})"
        print(f"- {customer_id} — ${charge:,.2f}/month — {details}")


def household_churn(customers):
    totals, losses = Counter(), Counter()
    answers = ("Yes", "No")
    for row in customers:
        group = row["partner"], row["dependents"]
        if all(value in answers for value in (*group, row["churn"])):
            totals[group] += 1
            losses[group] += row["churn"] == "Yes"

    print("\nHow does churn differ by partner and dependent status?")
    print("Share who left among customers with all three statuses recorded.")
    rates = {}
    for partner, dependents in product(answers, repeat=2):
        group = partner, dependents
        total = totals[group]
        if total:
            rates[group] = losses[group] / total
            result = f"{rates[group]:.1%} ({losses[group]:,} of {total:,})"
        else:
            result = "No records"
        print(f"- Has a partner? {partner}. Has dependents? {dependents}. {result}")

    if len(rates) == 4:
        if all(rates["No", d] > rates["Yes", d] for d in answers):
            print("Churn was higher for customers without a partner in both dependent groups.")
        if all(rates[p, "No"] > rates[p, "Yes"] for p in answers):
            print("Churn was higher for customers without dependents in both partner groups.")
    print("These are observed churn rates for groups of customers.")


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        customers = list(csv.DictReader(source))
    highest_bills(customers)
    household_churn(customers)


if __name__ == "__main__":
    main()
