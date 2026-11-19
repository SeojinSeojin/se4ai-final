"""Answer two customer churn questions using the local MOOT CSV."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def churn_rate(outcomes):
    return sum(outcomes) / len(outcomes)


def describe(outcomes):
    if not outcomes:
        return "no recorded outcomes"
    return f"{sum(outcomes):,} of {len(outcomes):,} left ({churn_rate(outcomes):.1%})"


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        rows = [row for row in csv.DictReader(source) if row["churn"] in {"Yes", "No"}]

    by_lines = defaultdict(list)
    priced = []
    for row in rows:
        left = row["churn"] == "Yes"
        by_lines[row["multipleLines"]].append(left)
        charge = row["MonthlyCharges-"].strip()
        if charge not in {"", "?"}:
            priced.append((float(charge), row["contract"], left))

    print("Are customers with more phone lines less likely to switch?")
    for value, label in (
        ("No", "One phone line"),
        ("Yes", "Multiple phone lines"),
        ("No_phone_service", "No phone service"),
    ):
        print(f"  {label}: {describe(by_lines[value])}.")
    one, multiple = by_lines["No"], by_lines["Yes"]
    if one and multiple:
        difference = 100 * (churn_rate(multiple) - churn_rate(one))
        if difference:
            answer, direction = ("No", "higher") if difference > 0 else ("Yes", "lower")
            print(f"  {answer}. Observed churn was {abs(difference):.1f} percentage "
                  f"points {direction} for customers with multiple lines.")
        else:
            print("  Both groups left at the same rate.")
    print("  The data records who left. It does not say whether they switched providers "
          "or what would happen if they added a line.")

    print("\nWhich customers pay little and almost never leave?")
    if not priced:
        print("  No monthly bills are available for customers with recorded churn.")
        return
    # Use the bill at the 25th percentile by nearest rank, retaining ties.
    charges = sorted(charge for charge, _, _ in priced)
    cutoff = charges[(len(charges) - 1) // 4]
    print(f"  Low-paying means roughly the lowest quarter of monthly bills "
          f"(at most ${cutoff:.2f}, including ties).")
    groups = defaultdict(list)
    for charge, contract, left in priced:
        if charge <= cutoff and contract not in {"", "?"}:
            groups[contract.replace("_", "-").lower()].append((charge, left))
    if not groups:
        print("  No low-paying customers have a recorded contract type.")
        return

    outcomes = {contract: [left for _, left in group] for contract, group in groups.items()}
    ranked = sorted(outcomes, key=lambda contract: (
        churn_rate(outcomes[contract]), -len(outcomes[contract]), contract
    ))
    for contract in ranked:
        print(f"  {contract.capitalize()} customers: {describe(outcomes[contract])}.")
    lowest = ranked[0]
    typical_bill = median(charge for charge, _ in groups[lowest])
    print(f"  Lowest priority for promotions: low-paying {lowest} customers "
          f"(median bill ${typical_bill:.2f}/month). They had the lowest observed "
          "churn among low-paying customers grouped by contract.")


if __name__ == "__main__":
    main()
