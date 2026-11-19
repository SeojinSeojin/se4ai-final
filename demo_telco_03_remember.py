"""Compare churn by phone lines and identify low-bill promotion priorities."""

from collections import Counter

from demo_telco_01_remember import read_customers, readable
from demo_telco_02_remember import MONTHLY_CHARGES


def churn_by(customers, field):
    customers = list(customers)
    totals = Counter(c[field] for c in customers if c[field] is not None)
    departures = Counter(c[field] for c in customers if c["churn"] == "Yes")
    return {
        value: (departures[value] / total, departures[value], total)
        for value, total in totals.items()
    }


def show_rate(label, stats):
    rate, left, total = stats
    print(f"  {label} — {rate:.1%} left ({left:,} of {total:,}).")


def main():
    customers = [c for c in read_customers() if c["churn"] in ("Yes", "No")]
    print("Are customers with more phone lines less likely to leave?")
    rates = churn_by(customers, "multipleLines")
    if "Yes" in rates and "No" in rates:
        multiple, single = rates["Yes"][0], rates["No"][0]
        if multiple == single:
            print("  Customers with one line and multiple lines left at the same rate.")
        else:
            answer = "Yes" if multiple < single else "No"
            direction = "lower" if multiple < single else "higher"
            gap = 100 * abs(multiple - single)
            print(f"  {answer}. In these records, churn was {gap:.1f} percentage points"
                  f" {direction} for customers with multiple lines.")
    for value, label in (("Yes", "Multiple lines"), ("No", "One line"),
                         ("No_phone_service", "No phone service")):
        if value in rates:
            show_rate(label, rates[value])

    print("\nWhich customers pay little and rarely leave?")
    billed = [c for c in customers if c[MONTHLY_CHARGES] is not None]
    if not billed:
        print("  No records have both a monthly bill and a known churn status.")
        return
    charges = sorted(c[MONTHLY_CHARGES] for c in billed)
    cutoff = charges[(len(charges) - 1) // 4]
    print(f"  Low bills are ${cutoff:,.2f} per month or less, roughly the lowest quarter.")
    rates = churn_by((c for c in billed if c[MONTHLY_CHARGES] <= cutoff), "contract")
    for rank, (contract, stats) in enumerate(sorted(rates.items(), key=lambda item: item[1])):
        term = readable(contract).replace(" years", " year").replace(" ", "-")
        label = f"{term.capitalize()} contract"
        show_rate(f"Lowest promotion priority: {label}" if rank == 0 else label, stats)


if __name__ == "__main__":
    main()
