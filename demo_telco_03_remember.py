"""Compare churn by phone line status and among low-bill customers."""

import csv
from collections import Counter
from decimal import Decimal

from demo_telco_01_remember import DATA, MISSING, label


def churn_rates(customers, column):
    totals, losses = Counter(), Counter()
    for row in customers:
        group = row[column]
        if group not in MISSING:
            totals[group] += 1
            losses[group] += row["churn"] == "Yes"
    return {group: (losses[group] / total, losses[group], total)
            for group, total in totals.items()}


def show_rate(name, result):
    rate, lost, total = result
    print(f"- {name} — {rate:.1%} left ({lost:,} of {total:,}).")


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        customers = [row for row in csv.DictReader(source)
                     if row["churn"] in {"Yes", "No"}]

    print("Are customers with more phone lines less likely to leave?")
    lines = churn_rates(customers, "multipleLines")
    for group, name in (("No", "One phone line"), ("Yes", "Multiple phone lines"),
                        ("No_phone_service", "No phone service")):
        if group in lines:
            show_rate(name, lines[group])
    if "Yes" in lines and "No" in lines:
        difference = 100 * (lines["Yes"][0] - lines["No"][0])
        if difference:
            direction = "higher" if difference > 0 else "lower"
            print(f"Customers with multiple lines had {abs(difference):.1f} percentage "
                  f"points {direction} churn than customers with one line.")
        else:
            print("Customers with one line and multiple lines left at the same rate.")

    print("\nWhich low-paying customers are the lowest priority for promotions?")
    bill_limit = Decimal("25")
    low_bill = []
    for row in customers:
        charge = row["MonthlyCharges-"].strip()
        if charge not in MISSING and Decimal(charge) <= bill_limit:
            low_bill.append(row)

    contracts = churn_rates(low_bill, "contract")
    print(f"Among customers paying ${bill_limit:.0f} a month or less, "
          "here is the share who left by contract type.")
    if not contracts:
        print("No customers in this price range had known contract and churn status.")
        return
    ranked = sorted(contracts, key=contracts.get)
    for contract in ranked:
        show_rate(f"{label(contract).capitalize()} contract", contracts[contract])
    print(f"Lowest priority for retention promotions based on observed churn "
          f"and monthly bills — customers on {label(ranked[0]).lower()} contracts "
          f"paying ${bill_limit:.0f} a month or less.")


if __name__ == "__main__":
    main()
