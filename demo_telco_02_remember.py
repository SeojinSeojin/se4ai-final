"""Show the highest monthly bills and observed churn by family status."""

from collections import Counter
from itertools import product

from demo_marketing_01_remember import load_moot
from demo_telco_01_remember import DATA, SERVICES, display


def print_highest_bills(customers):
    print("Which customers pay the highest monthly bills?")
    ranked = sorted(
        (row for row in customers if "MonthlyCharges-" in row),
        key=lambda row: row["MonthlyCharges-"],
        reverse=True,
    )
    if not ranked:
        print("No monthly bills were recorded.")
        return

    print("Top 10 by recorded monthly bill, including ties at the cutoff.")
    cutoff = ranked[min(9, len(ranked) - 1)]["MonthlyCharges-"]
    for row in ranked:
        bill = row["MonthlyCharges-"]
        if bill < cutoff:
            break
        services = []
        unknown = []
        for field, label in SERVICES.items():
            value = row.get(field)
            if value == "Yes":
                services.append(label)
            elif value is None:
                unknown.append(label)
            elif field == "internetService" and value != "No":
                services.append(f"{display(value)} internet")
        service_list = ", ".join(services) or "No services listed as active"
        if unknown:
            service_list += f" (unknown: {', '.join(unknown)})"
        print(f"- {row.get('customerID', 'Unknown ID')} — ${bill:,.2f}/month — {service_list}")


def print_family_churn(customers):
    print("\nHow often did customers leave by partner and dependent status?")
    print("These rates show how many customers in each group left in the dataset.")
    groups = Counter((row.get("partner"), row.get("dependents"), row.get("churn"))
                     for row in customers)
    rates = []
    for partner, dependents in product(("Yes", "No"), repeat=2):
        left = groups[partner, dependents, "Yes"]
        total = left + groups[partner, dependents, "No"]
        label = f"Partner: {partner}, dependents: {dependents}"
        if total:
            rates.append((left / total, label))
            print(f"- {label} — {left / total:.1%} ({left:,} of {total:,} left)")
        else:
            print(f"- {label} — no recorded churn outcomes")

    if len(rates) > 1:
        highest, highest_group = max(rates)
        lowest, lowest_group = min(rates)
        print(f"The highest rate ({highest_group.lower()}) was "
              f"{100 * (highest - lowest):.1f} percentage points above "
              f"the lowest ({lowest_group.lower()}).")


def main():
    customers = [row for _, row in load_moot(DATA)]
    print_highest_bills(customers)
    print_family_churn(customers)


if __name__ == "__main__":
    main()
