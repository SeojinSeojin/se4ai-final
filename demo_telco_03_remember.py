"""Compare phone-line churn and identify low-priority promotion customers."""

from collections import Counter, defaultdict
from statistics import quantiles

from demo_marketing_01_remember import read_moot
from demo_telco_01_remember import DATA


def print_rates(groups):
    for label, outcomes in groups.items():
        total = sum(outcomes.values())
        if total:
            left = outcomes["Yes"]
            print(f"- {label} — {left / total:.1%} left ({left:,} of {total:,}).")


def print_line_churn(customers):
    print("Are customers with more phone lines less likely to leave?")
    labels = {"No": "One line", "Yes": "Multiple lines", "No_phone_service": "No phone service"}
    groups = {label: Counter() for label in labels.values()}
    for row in customers:
        label = labels.get(row["multipleLines"])
        if label:
            groups[label][row["churn"]] += 1
    print_rates(groups)
    one, multiple = groups["One line"], groups["Multiple lines"]
    if one and multiple:
        gap = multiple["Yes"] / sum(multiple.values()) - one["Yes"] / sum(one.values())
        direction = "higher" if gap > 0 else "lower"
        if gap:
            print(f"Customers with multiple lines had a {100 * abs(gap):.1f}"
                  + f" percentage point {direction} churn rate than customers with one line.")
        else:
            print("Customers with one line and multiple lines left at the same rate.")
        print("These figures compare observed rates and do not establish what caused customers to leave.")


def print_promotion_priority(customers):
    print("\nWhich low-paying customers should be last in line for promotions?")
    charge = "MonthlyCharges-"
    billed = [row for row in customers if row[charge] is not None]
    if len(billed) < 2:
        print("Too few monthly bills were recorded to identify a low-paying group.")
        return

    cutoff = quantiles([row[charge] for row in billed], method="inclusive")[0]
    groups = defaultdict(Counter)
    for row in billed:
        if row[charge] <= cutoff and row["contract"] is not None:
            groups[row["contract"].replace("_", " ")][row["churn"]] += 1

    print(f"Low-paying means a monthly bill at or below ${cutoff:,.2f}, "
          "the cutoff for the lowest quarter of bills.")
    print_rates(groups)
    eligible = [label for label, counts in groups.items()
                if sum(counts.values()) >= 100 and counts["Yes"] / sum(counts.values()) < 0.01]
    if eligible:
        print(f"Give active customers in these contract groups the lowest promotion priority "
              f"if they pay ${cutoff:,.2f} or less per month — {', '.join(eligible)}.")
    else:
        print("No low-paying contract group met the threshold for lowest promotion priority.")
    print("The rule looks for groups with at least 100 records and fewer than 1 in 100 leaving.")


if __name__ == "__main__":
    customers = [row for row in read_moot(DATA) if row["churn"] in ("Yes", "No")]
    print_line_churn(customers)
    print_promotion_priority(customers)
