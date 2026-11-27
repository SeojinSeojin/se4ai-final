"""Report the highest monthly bills and churn by household group."""

from collections import Counter, defaultdict

from demo_telco_01_remember import DATA, SERVICES, load_customers


MONTHLY = "MonthlyCharges-"


def show_highest_bills(customers):
    print("1. Which customers pay the highest monthly bills?")
    ranked = sorted(
        (customer for customer in customers if customer[MONTHLY] is not None),
        key=lambda customer: (-customer[MONTHLY], customer["customerID"]),
    )
    if not ranked:
        print("  No monthly bills were recorded.")
        return

    print("The 10 highest monthly bills, including any ties at the cutoff,")
    print("with the services each customer has on record.")
    cutoff = ranked[min(10, len(ranked)) - 1][MONTHLY]
    for customer in ranked:
        if customer[MONTHLY] < cutoff:
            break
        services = [
            label for field, label in SERVICES.items() if customer[field] == "Yes"
        ]
        internet = customer["internetService"]
        if internet and internet != "No":
            services.insert(0, f"{internet.replace('_', ' ')} internet")
        package = ", ".join(services) or "No active services recorded"
        print(f"  {customer['customerID']} | ${customer[MONTHLY]:,.2f}/month | {package}")


def show_household_churn(customers):
    print("\n2. How does churn differ by partner and dependent status?")
    print("Churn rate is the share of customers in each group who left.")
    groups = defaultdict(Counter)
    for customer in customers:
        partner, dependents, churn = (
            customer["partner"], customer["dependents"], customer["churn"]
        )
        if all(value in {"Yes", "No"} for value in (partner, dependents, churn)):
            groups[partner, dependents][churn] += 1

    for partner, partner_label in (("No", "No partner"), ("Yes", "Has partner")):
        for dependents, label in (("No", "no dependents"), ("Yes", "has dependents")):
            counts = groups[partner, dependents]
            total = sum(counts.values())
            left = counts["Yes"]
            result = f"{left / total:.1%} ({left:,} of {total:,} left)" if total else "No data"
            print(f"  {partner_label}, {label} | {result}")


def main():
    customers = load_customers(DATA)
    show_highest_bills(customers)
    show_household_churn(customers)


if __name__ == "__main__":
    main()
