"""Show the largest monthly bills and observed churn by household group."""

from collections import Counter, defaultdict

from demo_telco_01_remember import DATA, SERVICES, read_customers, readable


def print_highest_bills(customers):
    print("1. Who pays the highest monthly bills, and what services do they have?")
    ranked = sorted(
        (row for row in customers if row["MonthlyCharges-"] is not None),
        key=lambda row: row["MonthlyCharges-"],
        reverse=True,
    )
    if not ranked:
        print("No monthly bills are recorded.")
        return

    print("Top 10 customers by recorded monthly bill, including any ties at the cutoff.")
    cutoff = ranked[min(10, len(ranked)) - 1]["MonthlyCharges-"]
    for row in ranked:
        bill = row["MonthlyCharges-"]
        if bill < cutoff:
            break
        internet = row["internetService"]
        services = [label for column, label in SERVICES.items() if row[column] == "Yes"]
        if internet and internet != "No":
            services.insert(0, f"{readable(internet)} internet")
        unknown = [label.lower() for column, label in SERVICES.items() if row[column] is None]
        if internet is None:
            unknown.insert(0, "internet service")
        details = ", ".join(services) or "No active services recorded"
        if unknown:
            details += f" (unknown: {', '.join(unknown)})"
        print(f"  {row['customerID']} | ${bill:,.2f}/month | {details}")


def print_household_churn(customers):
    print("\n2. How does churn differ by partner and dependent status?")
    print("Share who left among customers with known household status and churn outcome.")
    groups = defaultdict(Counter)
    for row in customers:
        partner, dependents, churn = (row[name] for name in ("partner", "dependents", "churn"))
        if all(value in ("Yes", "No") for value in (partner, dependents, churn)):
            groups[partner, dependents][churn] += 1

    labels = {
        ("Yes", "Yes"): "Partner and dependents",
        ("Yes", "No"): "Partner only",
        ("No", "Yes"): "Dependents only",
        ("No", "No"): "Neither partner nor dependents",
    }
    rates = {}
    for group, label in labels.items():
        counts = groups[group]
        total = counts.total()
        if total:
            left = counts["Yes"]
            rates[label] = left / total
            print(f"  {label}: {rates[label]:.1%} ({left:,} of {total:,} left)")
        else:
            print(f"  {label}: no complete records")

    if len(set(rates.values())) > 1:
        highest = max(rates, key=rates.get)
        lowest = min(rates, key=rates.get)
        gap = 100 * (rates[highest] - rates[lowest])
        print(f"  The highest observed rate ({highest.lower()}) was {gap:.1f} percentage "
              f"points above the lowest ({lowest.lower()}).")
    print("These rates describe what happened in this dataset.")


def main():
    customers = [row for _, row in read_customers(DATA)]
    print_highest_bills(customers)
    print_household_churn(customers)


if __name__ == "__main__":
    main()
