"""Describe observed churn and identify low-priority promotion segments."""

import csv
from collections import Counter, defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
LOW_CHURN_RATE = 0.05
MIN_GROUP_SIZE = 30


def churn_rate(outcomes):
    return outcomes[True] / outcomes.total()


def describe(outcomes):
    return f"{churn_rate(outcomes):.1%} ({outcomes[True]:,} of {outcomes.total():,} left)"


def main():
    by_lines = defaultdict(Counter)
    billed_customers = []
    overall = Counter()

    with DATA.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row["churn"] not in ("Yes", "No"):
                continue
            left = row["churn"] == "Yes"
            overall[left] += 1
            if row["phoneService"] == "Yes" and row["multipleLines"] in ("Yes", "No"):
                by_lines[row["multipleLines"]][left] += 1

            bill = row["MonthlyCharges-"].strip()
            if bill not in ("", "?"):
                billed_customers.append((float(bill), row["contract"], left))

    one_line, multiple_lines = by_lines["No"], by_lines["Yes"]
    gap = 100 * (churn_rate(multiple_lines) - churn_rate(one_line))
    print("Are customers with more lines less likely to switch?")
    if gap == 0:
        print("  Both groups left at the same rate.")
    else:
        answer, direction = ("No", "more") if gap > 0 else ("Yes", "less")
        print(f"  {answer}. Customers with multiple lines were {abs(gap):.1f} percentage "
              f"points {direction} likely to leave.")
    print(f"  One phone line: {describe(one_line)}.")
    print(f"  Multiple phone lines: {describe(multiple_lines)}.")
    print("  This comparison covers phone subscribers and measures whether they left.")

    bills = sorted(bill for bill, _, _ in billed_customers)
    cutoff = bills[(len(bills) - 1) // 4]
    by_contract = defaultdict(Counter)
    for bill, contract, left in billed_customers:
        if bill <= cutoff and contract not in ("", "?"):
            by_contract[contract][left] += 1

    print("\nWhich customers are the lowest priority for promotions?")
    print(f"  Low bills are ${cutoff:.2f} per month or less (the bottom quarter, including ties).")
    print(f"  Among these customers, look for contract groups with under {LOW_CHURN_RATE:.0%} "
          f"churn and at least {MIN_GROUP_SIZE} customers.")
    ranked = sorted(by_contract.items(), key=lambda group: churn_rate(group[1]))
    for contract, outcomes in ranked:
        label = contract.replace("_", "-").capitalize()
        priority = ""
        if outcomes.total() >= MIN_GROUP_SIZE and churn_rate(outcomes) < LOW_CHURN_RATE:
            priority = " — low promotion priority"
        print(f"  {label}: {describe(outcomes)}{priority}.")
    print(f"  Across all customers with a recorded outcome, {describe(overall)}.")


if __name__ == "__main__":
    main()
