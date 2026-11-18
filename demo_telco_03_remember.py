"""Summarize observed customer churn and identify low-priority promotion groups."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import quantiles


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
LINE_LABELS = {
    "No": "One phone line",
    "Yes": "Multiple phone lines",
    "No_phone_service": "No phone service",
}
INTERNET_LABELS = {"No": "no internet service", "DSL": "DSL", "Fiber_optic": "fiber internet"}
LOW_CHURN = 0.02
MIN_GROUP_SIZE = 50


def describe(counts):
    total = sum(counts.values())
    left = counts["Yes"]
    return f"{left:,} of {total:,} left ({left / total:.1%})"


def main():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        customers = list(csv.DictReader(source))

    by_lines = defaultdict(Counter)
    for customer in customers:
        lines = customer["multipleLines"]
        churn = customer["churn"]
        if lines in LINE_LABELS and churn in {"Yes", "No"}:
            by_lines[lines][churn] += 1

    print("Are customers with more lines less likely to leave?")
    for lines, label in LINE_LABELS.items():
        if by_lines[lines]:
            print(f"  {label}: {describe(by_lines[lines])}")
    one_line = by_lines["No"]
    multiple_lines = by_lines["Yes"]
    if one_line and multiple_lines:
        gap = multiple_lines["Yes"] / sum(multiple_lines.values())
        gap -= one_line["Yes"] / sum(one_line.values())
        if gap:
            answer = "No" if gap > 0 else "Yes"
            direction = "higher" if gap > 0 else "lower"
            print(f"  {answer}. Churn was {abs(gap) * 100:.1f} percentage points"
                  + f" {direction} for customers with multiple lines.")
        else:
            print("  Both groups had the same churn rate.")
        print("  These figures describe what happened in the data.")

    billed_customers = [
        (float(customer["MonthlyCharges-"]), customer)
        for customer in customers
        if customer["MonthlyCharges-"].strip() not in {"", "?"}
    ]
    cutoff = quantiles([charge for charge, _ in billed_customers], n=4, method="inclusive")[0]
    by_plan = defaultdict(Counter)
    for charge, customer in billed_customers:
        contract = customer["contract"]
        internet = customer["internetService"]
        churn = customer["churn"]
        if charge <= cutoff and contract not in {"", "?"} and internet in INTERNET_LABELS:
            if churn in {"Yes", "No"}:
                by_plan[contract, internet][churn] += 1

    print("\nWhich customers are the lowest priority for retention promotions?")
    print(f"  Low monthly bill means ${cutoff:.2f} or less, the bottom quarter of bills.")
    print(f"  Look for groups with at least {MIN_GROUP_SIZE} customers and churn of {LOW_CHURN:.0%} or less.")
    qualifying = []
    for plan, counts in by_plan.items():
        total = sum(counts.values())
        rate = counts["Yes"] / total
        if total >= MIN_GROUP_SIZE and rate <= LOW_CHURN:
            qualifying.append((rate, plan, counts))

    for _, (contract, internet), counts in sorted(qualifying):
        contract_label = contract.replace("_", "-").lower()
        print(f"  {contract_label.capitalize()} contract, {INTERNET_LABELS[internet]}: {describe(counts)}")
    if qualifying:
        print("  Put these customers at the bottom of the list for retention offers.")
    else:
        print("  No group met both criteria.")


if __name__ == "__main__":
    main()
