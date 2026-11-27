"""Report the highest monthly bills and churn by household status."""

from collections import Counter
from itertools import product

from demo_telco_01_remember import DATA, SERVICES, display, load_customers


def print_highest_bills(customers, limit=5):
    charge = "MonthlyCharges-"
    ranked = sorted(
        (row for row in customers if row[charge] is not None),
        key=lambda row: row[charge],
        reverse=True,
    )
    print("Which customers pay the highest monthly bills?")
    if not ranked:
        print("No monthly charges are recorded.")
        return

    cutoff = ranked[min(limit, len(ranked)) - 1][charge]
    print(f"Showing up to the top {limit} customers, plus anyone tied at the cutoff.")
    for row in ranked:
        if row[charge] < cutoff:
            break
        internet = row["internetService"]
        services = [label for field, label in SERVICES.items() if row[field] == "Yes"]
        if internet not in (None, "No"):
            services.append(f"{display(internet)} internet")
        print(f"  {row['customerID']} — ${row[charge]:,.2f}/month — "
              f"{', '.join(services) or 'No active services recorded'}")


def print_household_churn(customers):
    totals, departures = Counter(), Counter()
    statuses = ("Yes", "No")
    for row in customers:
        partner, dependents, churn = row["partner"], row["dependents"], row["churn"]
        if partner in statuses and dependents in statuses and churn in statuses:
            group = partner, dependents
            totals[group] += 1
            departures[group] += churn == "Yes"

    print("\nHow does churn differ by partner and dependent status?")
    print("Observed share who left among customers with all three fields recorded.")
    print(f"  {'Partner':<9} {'Dependents':<12} {'Churn rate':>10}   Customers who left")
    labels = {
        ("Yes", "Yes"): "Customers with both a partner and dependents",
        ("Yes", "No"): "Customers with a partner and no dependents",
        ("No", "Yes"): "Customers with dependents and no partner",
        ("No", "No"): "Customers with neither a partner nor dependents",
    }
    rates = {}
    for group in product(statuses, repeat=2):
        partner, dependents = group
        if totals[group]:
            rates[group] = departures[group] / totals[group]
            result = f"{rates[group]:10.1%}   {departures[group]:,} of {totals[group]:,}"
        else:
            result = "    No data"
        print(f"  {partner:<9} {dependents:<12} {result}")

    if len(rates) > 1:
        highest = max(rates, key=rates.get)
        lowest = min(rates, key=rates.get)
        gap = 100 * (rates[highest] - rates[lowest])
        if gap:
            print(f"{labels[highest]} had the highest observed churn rate. "
                  f"Their rate was {gap:.1f} percentage points above the lowest group "
                  f"({labels[lowest].lower()}).")


if __name__ == "__main__":
    customers = [row for _, row in load_customers(DATA)]
    print_highest_bills(customers)
    print_household_churn(customers)
