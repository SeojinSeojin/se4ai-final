"""Show John the highest monthly bills and churn by household group."""

from collections import Counter, defaultdict

from demo_marketing_01_remember import read_moot
from demo_telco_01_remember import DATA, SERVICES


def show_highest_bills(customers):
    billed = (row for row in customers if row["MonthlyCharges"] is not None)
    highest = sorted(billed, key=lambda row: (-row["MonthlyCharges"], row["customerID"]))[:10]

    print("Which customers pay the highest monthly bills?")
    print("Top 10 by monthly charge, with the services on each account.")
    for row in highest:
        services = [label for field, label in SERVICES.items() if row[field] == "Yes"]
        internet = row["internetService"]
        if internet in ("DSL", "Fiber_optic"):
            services.insert(0, f"{internet.replace('_', ' ')} internet")
        print(f"  {row['customerID']} | ${row['MonthlyCharges']:,.2f} per month")
        print(f"    {', '.join(services) or 'No active services listed'}")


def show_household_churn(customers):
    groups = defaultdict(Counter)
    for row in customers:
        household = (row["partner"], row["dependents"])
        if all(value in ("Yes", "No") for value in household) and row["churn"] in ("Yes", "No"):
            groups[household][row["churn"]] += 1

    print("\nHow does churn differ by partner and dependent status?")
    print("Share of customers in each group who left, using records with known status.")
    rates = []
    for (partner, dependents), outcomes in groups.items():
        left = outcomes["Yes"]
        total = sum(outcomes.values())
        label = f"{'Partner' if partner == 'Yes' else 'No partner'}, " \
                f"{'dependents' if dependents == 'Yes' else 'no dependents'}"
        rates.append((left / total, label, left, total))

    for rate, label, left, total in sorted(rates, reverse=True):
        print(f"  {label} | {rate:.1%} ({left:,} of {total:,} left)")
    if rates:
        highest, lowest = max(rates), min(rates)
        print(f"The highest and lowest groups differ by "
              f"{(highest[0] - lowest[0]) * 100:.1f} percentage points.")


def main():
    customers = list(read_moot(DATA))
    show_highest_bills(customers)
    show_household_churn(customers)


if __name__ == "__main__":
    main()
