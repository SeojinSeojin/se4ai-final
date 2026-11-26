"""Summarize observed customer churn for two retention decisions."""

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
CONTRACT_LABELS = {
    "Month_to_month": "Month-to-month",
    "One_year": "One-year contract",
    "Two_year": "Two-year contract",
}


def churn_rate(outcomes):
    return outcomes["Yes"] / outcomes.total()


def describe(outcomes):
    if not outcomes:
        return "no customers with a recorded churn outcome"
    return f"{churn_rate(outcomes):.1%} left ({outcomes['Yes']:,} of {outcomes.total():,})"


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        customers = list(csv.DictReader(source))

    by_lines = defaultdict(Counter)
    bills = []
    for customer in customers:
        outcome = customer["churn"].strip()
        if outcome in {"Yes", "No"}:
            by_lines[customer["multipleLines"].strip()][outcome] += 1
        monthly_charge = customer["MonthlyCharges-"].strip()
        if monthly_charge not in {"", "?"}:
            bills.append((float(monthly_charge), customer["contract"].strip(), outcome))

    print("1. Are customers with more lines less likely to leave?")
    for lines, label in LINE_LABELS.items():
        print(f"   {label}: {describe(by_lines[lines])}")
    if by_lines["Yes"] and by_lines["No"]:
        difference = 100 * (churn_rate(by_lines["Yes"]) - churn_rate(by_lines["No"]))
        if difference:
            answer, direction = ("No", "higher") if difference > 0 else ("Yes", "lower")
            print(f"   {answer}. The observed churn rate was {abs(difference):.1f} percentage "
                  f"points {direction} for customers with multiple lines.")
        else:
            print("   Both groups had the same observed churn rate.")
        print("   These figures compare the groups as observed, without adjusting for other factors.")
    else:
        print("   There are too few recorded outcomes to compare the two groups.")

    print()
    print("2. Which low-paying customers are the lowest priority for promotions?")
    if len(bills) < 2:
        print("   There are too few recorded monthly bills to identify low-paying customers.")
        return
    cutoff = quantiles([charge for charge, _, _ in bills], n=4, method="inclusive")[0]
    print(f"   Low-paying means a monthly bill at or below ${cutoff:.2f}, the 25th percentile.")
    by_contract = defaultdict(Counter)
    for charge, contract, outcome in bills:
        if charge <= cutoff and contract in CONTRACT_LABELS and outcome in {"Yes", "No"}:
            by_contract[contract][outcome] += 1

    if not by_contract:
        print("   There are no recorded churn outcomes for low-paying customers with known contracts.")
        return
    ranked = sorted(by_contract, key=lambda contract: churn_rate(by_contract[contract]))
    lowest = ranked[0]
    print(f"   Lowest priority: customers on a {CONTRACT_LABELS[lowest].lower()} "
          f"who pay ${cutoff:.2f} a month or less.")
    for contract in ranked:
        print(f"   {CONTRACT_LABELS[contract]}: {describe(by_contract[contract])}")


if __name__ == "__main__":
    main()
