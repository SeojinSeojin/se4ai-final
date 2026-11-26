"""Identify high-paying retention prospects and estimate churn from similar accounts."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "MonthlyCharges-"
MIN_COHORT = 40


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            customer = {}
            for name, raw_value in row.items():
                if name.endswith("X"):
                    continue
                value = raw_value.strip()
                if not value or value == "?":
                    customer[name] = None
                elif name[0].isupper():
                    customer[name] = float(value)
                else:
                    customer[name] = value
            if customer["churn"] in {"Yes", "No"}:
                yield customer


def cohort_keys(customer):
    contract = customer["contract"]
    tenure = customer["tenure"]
    months = int(tenure) if tenure is not None else None
    tenure_band = (
        None if months is None else
        sum(months >= boundary for boundary in (4, 13, 25))
    )
    internet = customer["internetService"]
    bill = customer[MONTHLY]
    bill_band = None if bill is None else int(bill // 25)

    for key in (
        (contract, tenure_band, internet, bill_band),
        (contract, tenure_band, internet),
        (contract, tenure_band),
        (contract,),
        (),
    ):
        if None not in key:
            yield key


def build_cohorts(customers):
    cohorts = defaultdict(lambda: [0, 0])
    for customer in customers:
        for key in cohort_keys(customer):
            counts = cohorts[key]
            counts[0] += customer["churn"] == "Yes"
            counts[1] += 1
    return cohorts


def estimate(cohorts, customer, exclude_current=False):
    for key in cohort_keys(customer):
        churned, total = cohorts.get(key, (0, 0))
        # Shortlisted accounts are historically labeled No. Leave each one out
        # of its own comparison group when scoring it.
        total -= exclude_current
        if total >= MIN_COHORT or not key:
            return churned / total, churned, total


def nonnegative_number(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("enter a finite, nonnegative number")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", choices=("Month_to_month", "One_year", "Two_year"))
    parser.add_argument("--tenure", type=nonnegative_number, help="months as a customer")
    parser.add_argument("--internet", choices=("DSL", "Fiber_optic", "No"))
    parser.add_argument("--monthly", type=nonnegative_number, help="monthly bill in dollars")
    args = parser.parse_args()
    supplied = (args.contract, args.tenure, args.internet, args.monthly)
    example = all(value is None for value in supplied)
    if not example and any(value is None for value in supplied):
        parser.error("provide --contract, --tenure, --internet and --monthly together")
    if args.tenure is not None and not args.tenure.is_integer():
        parser.error("--tenure must be a whole number of months")
    contract, tenure, internet, monthly = (
        ("Month_to_month", 0, "Fiber_optic", 90.0) if example else supplied
    )
    profile = {
        "contract": contract, "tenure": tenure, "internetService": internet, MONTHLY: monthly,
    }

    customers = list(read_customers())
    cohorts = build_cohorts(customers)
    retained = [
        customer for customer in customers
        if customer["churn"] == "No" and customer[MONTHLY] is not None
    ]
    # Select the top tenth by monthly bill, including ties at the boundary.
    bills = sorted((customer[MONTHLY] for customer in retained), reverse=True)
    cutoff = bills[math.ceil(len(bills) / 10) - 1]
    prospects = []
    for customer in retained:
        if customer[MONTHLY] >= cutoff:
            rate, churned, total = estimate(cohorts, customer, exclude_current=True)
            prospects.append((rate, customer[MONTHLY], customer["customerID"], churned, total))
    prospects.sort(key=lambda row: (-row[0], -row[1], row[2]))

    print("Which high-paying customers should we contact first?")
    print(f"Among accounts recorded as staying, the top 10% by monthly bill starts at "
          f"${cutoff:.2f}. Here are five to check first, ranked by how often similar "
          "customers left. Higher bills break ties.")
    for rate, bill, customer_id, churned, total in prospects[:5]:
        print(f"  {customer_id} | ${bill:.2f}/month | {rate:.1%} of similar customers "
              f"left ({churned} of {total})")
    print("Comparison groups use contract, time as a customer, internet service and "
          "monthly bill, with broader groups used when fewer than 40 matches are available.")

    print("\nHow likely is the new customer to leave in the next year?")
    if example:
        print("No new customer details were supplied, so this is an example.")
    print(f"  {contract.replace('_', ' ')}, {int(tenure)} months as a customer, "
          f"{internet.replace('_', ' ') if internet != 'No' else 'no internet service'}, "
          f"${monthly:.2f}/month")
    rate, churned, total = estimate(cohorts, profile)
    overall, _, _ = estimate(cohorts, dict.fromkeys(profile))
    print(f"  {rate:.1%} of similar customers left ({churned} of {total}), compared "
          f"with {overall:.1%} across all accounts.")
    print("  The file records whether customers left, but gives no follow-up dates. "
          "A one-year probability cannot be measured from this file. Use the historical "
          "percentage as a guide to relative risk.")
    if example:
        print("  To score an actual customer, supply --contract, --tenure, --internet "
              "and --monthly. Use --help for the accepted values.")


if __name__ == "__main__":
    main()
