"""Compare churn by phone-line group and identify low-priority promotions."""

from collections import Counter
from statistics import quantiles

from demo_telco_01_remember import DATA, display, load_customers


def churn_by(customers, field):
    totals, left = Counter(), Counter()
    for row in customers:
        group = row[field]
        if group is not None:
            totals[group] += 1
            left[group] += row["churn"] == "Yes"
    return {group: (left[group], total) for group, total in totals.items()}


def print_rate(label, counts):
    left, total = counts
    print(f"  {label}: {left / total:.1%} ({left:,} of {total:,} left)")


def print_line_churn(customers):
    print("Are customers with more phone lines less likely to switch?")
    rates = churn_by(customers, "multipleLines")
    if "Yes" in rates and "No" in rates:
        multi_left, multi_total = rates["Yes"]
        single_left, single_total = rates["No"]
        gap = 100 * (multi_left / multi_total - single_left / single_total)
        if gap > 0:
            print(f"No. Customers with multiple lines left {gap:.1f} percentage points more often.")
        elif gap < 0:
            print(f"Yes. Customers with multiple lines left {-gap:.1f} percentage points less often.")
        else:
            print("Both groups left at the same rate.")
    else:
        print("There are too few recorded line groups to compare.")
    for group, label in (("Yes", "Multiple lines"), ("No", "One line"),
                         ("No_phone_service", "No phone service")):
        if group in rates:
            print_rate(label, rates[group])
    print("The data records who left, without saying whether they switched providers.")


def print_low_priority(customers):
    print("\nWhich low-paying customers are the lowest priority for promotions?")
    charge = "MonthlyCharges-"
    billed = [row for row in customers if row[charge] is not None]
    if not billed:
        print("No monthly bills are recorded.")
        return

    bills = [row[charge] for row in billed]
    cutoff = quantiles(bills, method="inclusive")[0] if len(bills) > 1 else bills[0]
    print(f"Low-paying means a monthly bill of ${cutoff:,.2f} or less "
          "(the lowest quarter of recorded bills, including ties).")
    rates = churn_by((row for row in billed if row[charge] <= cutoff), "contract")
    if not rates:
        print("No contract types are recorded for this group.")
        return

    ranked = sorted(rates, key=lambda group: rates[group][0] / rates[group][1])
    for group in ranked:
        print_rate(f"{display(group).capitalize().replace(' ', '-')} contract",
                   rates[group])
    lowest = display(ranked[0]).lower().replace(" year", "-year")
    print(f"Put customers on {lowest} contracts who pay ${cutoff:,.2f} or less "
          "last in line for retention offers. They had the lowest observed departure rate "
          "among low-paying customers with a recorded contract type.")


if __name__ == "__main__":
    customers = [row for _, row in load_customers(DATA) if row["churn"] in ("Yes", "No")]
    print_line_churn(customers)
    print_low_priority(customers)
