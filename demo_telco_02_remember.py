"""Identify the highest monthly bills and compare household churn rates."""

from collections import defaultdict

from demo_marketing_01_remember import read_moot
from demo_telco_01_remember import DATA, SERVICES


def print_highest_bills(customers):
    charge = "MonthlyCharges-"
    ranked = sorted(
        (row for row in customers if row[charge] is not None),
        key=lambda row: row[charge],
        reverse=True,
    )
    print("Which customers have the highest monthly bills?")
    if not ranked:
        print("No monthly bills were recorded.")
        return

    print("Top 10 by monthly bill, including any ties at the cutoff.")
    cutoff = ranked[min(10, len(ranked)) - 1][charge]
    for row in ranked:
        if row[charge] < cutoff:
            break
        services = [label for field, label in SERVICES.items() if row[field] == "Yes"]
        internet = row["internetService"]
        if internet not in (None, "No"):
            services.insert(0, f"{internet.replace('_', ' ')} internet")
        description = ", ".join(services) or "No active services listed"
        print(f"- {row['customerID']} — ${row[charge]:,.2f}/month — {description}.")


def print_household_churn(customers):
    groups = defaultdict(list)
    for row in customers:
        household = row["partner"], row["dependents"]
        if None not in household and row["churn"] in ("Yes", "No"):
            groups[household].append(row["churn"] == "Yes")

    print("\nHow often did customers leave by partner and dependent status?")
    rates = []
    for (partner, dependents), outcomes in groups.items():
        label = f"{'Partner' if partner == 'Yes' else 'No partner'}, " \
                f"{'dependents' if dependents == 'Yes' else 'no dependents'}"
        rates.append((sum(outcomes) / len(outcomes), label, sum(outcomes), len(outcomes)))

    rates.sort(reverse=True)
    for rate, label, left, total in rates:
        print(f"- {label} — {rate:.1%} left ({left:,} of {total:,}).")
    if len(rates) >= 2:
        gap = (rates[0][0] - rates[-1][0]) * 100
        print(f"The highest and lowest observed churn rates were {gap:.1f} percentage points apart.")


if __name__ == "__main__":
    customers = list(read_moot(DATA))
    print_highest_bills(customers)
    print_household_churn(customers)
