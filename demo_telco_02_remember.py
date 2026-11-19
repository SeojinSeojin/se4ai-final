"""Report the highest monthly bills and observed churn by household group."""

from collections import Counter
from itertools import product

from demo_telco_01_remember import SERVICE_FIELDS, read_customers, readable

MONTHLY_CHARGES = "MonthlyCharges-"
TOP_CUSTOMERS = 10


def show_highest_bills(customers):
    print("Who pays the highest monthly bills, and which services do they have?")
    ranked = sorted(
        (c for c in customers if c[MONTHLY_CHARGES] is not None),
        key=lambda c: c[MONTHLY_CHARGES],
        reverse=True,
    )
    if not ranked:
        print("  No monthly charges are available.")
        return

    cutoff = ranked[min(TOP_CUSTOMERS, len(ranked)) - 1][MONTHLY_CHARGES]
    print(f"  Top {min(TOP_CUSTOMERS, len(ranked))} by recorded monthly charge, including ties.")
    for customer in ranked:
        charge = customer[MONTHLY_CHARGES]
        if charge < cutoff:
            break
        internet = customer["internetService"]
        services = [f"Internet ({readable(internet)})"] if internet not in (None, "No") else []
        services.extend(label for field, label in SERVICE_FIELDS.items() if customer[field] == "Yes")
        service_list = ", ".join(services) or "No active services recorded"
        if any(customer[field] is None for field in ("internetService", *SERVICE_FIELDS)):
            service_list += " (some service details missing)"
        print(f"  {customer['customerID'] or 'Unknown ID'} · ${charge:,.2f}/month · {service_list}")


def show_household_churn(customers):
    print("\nHow does churn differ by partner and dependent status?")
    counts = Counter(
        (c["partner"], c["dependents"], c["churn"])
        for c in customers
        if c["partner"] in ("Yes", "No")
        and c["dependents"] in ("Yes", "No")
        and c["churn"] in ("Yes", "No")
    )
    print("  Rates show the share who left among customers with all three statuses recorded.")
    rates = {}
    for partner, dependents in product(("Yes", "No"), repeat=2):
        left = counts[partner, dependents, "Yes"]
        total = left + counts[partner, dependents, "No"]
        label = f"Partner {partner.lower()}, dependents {dependents.lower()}"
        if total:
            rates[partner, dependents] = left / total
            print(f"  {label} · {left / total:.1%} ({left:,} of {total:,} left)")
        else:
            print(f"  {label} · no records")

    if len(rates) == 4:
        both, neither = rates["Yes", "Yes"], rates["No", "No"]
        direction = "higher" if neither >= both else "lower"
        print(f"  Churn was {100 * abs(neither - both):.1f}"
              f" percentage points {direction} for customers with neither than for those with both.")


def main():
    customers = list(read_customers())
    show_highest_bills(customers)
    show_household_churn(customers)


if __name__ == "__main__":
    main()
