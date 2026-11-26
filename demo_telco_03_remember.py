"""Summarize observed churn by phone service and identify low-priority groups."""

import csv
from collections import Counter, defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
LOW_MONTHLY_CHARGE = 25
LOW_CHURN_RATE = 0.03
MIN_GROUP_SIZE = 50


def read_customer_groups():
    by_lines = defaultdict(Counter)
    by_plan = defaultdict(Counter)
    overall = Counter()

    with DATA.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            churn = row["churn"].strip()
            if churn not in {"Yes", "No"}:
                continue
            left = churn == "Yes"
            overall[left] += 1
            lines = row["multipleLines"].strip()
            if lines in {"Yes", "No", "No_phone_service"}:
                by_lines[lines][left] += 1

            charge = row["MonthlyCharges-"].strip()
            contract = row["contract"].strip()
            internet = row["internetService"].strip()
            if any(value in {"", "?"} for value in (charge, contract, internet)):
                continue
            if float(charge) <= LOW_MONTHLY_CHARGE:
                by_plan[contract, internet][left] += 1

    return by_lines, by_plan, overall


def churn_rate(counts):
    return counts[True] / sum(counts.values())


def describe_churn(counts):
    return f"{churn_rate(counts):.1%} left ({counts[True]:,} of {sum(counts.values()):,})"


def main():
    by_lines, by_plan, overall = read_customer_groups()

    print("Are customers with more phone lines less likely to leave?")
    for key, label in (
        ("No", "One line"),
        ("Yes", "Multiple lines"),
        ("No_phone_service", "No phone service"),
    ):
        if by_lines[key]:
            print(f"  {label}: {describe_churn(by_lines[key])}")
    if by_lines["Yes"] and by_lines["No"]:
        difference = churn_rate(by_lines["Yes"]) - churn_rate(by_lines["No"])
        if difference:
            direction = "lower" if difference < 0 else "higher"
            answer = "Yes" if difference < 0 else "No"
            print(f"{answer}. Churn was {100 * abs(difference):.1f}"
                  + f" percentage points {direction} for customers with multiple lines.")
        else:
            print("Both groups had the same observed churn rate.")
        print("These figures describe what happened in this dataset.")

    print()
    print("Which customers are lowest priority for retention promotions?")
    print(f"Look for plans costing ${LOW_MONTHLY_CHARGE} or less per month "
          f"with at least {MIN_GROUP_SIZE} customers and at most {LOW_CHURN_RATE:.0%} churn.")
    qualifying = [
        (plan, counts) for plan, counts in by_plan.items()
        if sum(counts.values()) >= MIN_GROUP_SIZE and churn_rate(counts) <= LOW_CHURN_RATE
    ]
    for (contract, internet), counts in sorted(
        qualifying, key=lambda group: (churn_rate(group[1]), group[0])
    ):
        contract_label = contract.replace("_", "-")
        internet_label = "no internet service" if internet == "No" else f"{internet} internet"
        print(f"  {contract_label} contract, {internet_label}: {describe_churn(counts)}")
    if not qualifying:
        print("  No customer groups met those cutoffs.")
    if overall:
        print(f"Across all customers with a recorded outcome, {describe_churn(overall)}.")


if __name__ == "__main__":
    main()
