"""Identify retention priorities and estimate churn from comparable accounts."""

import argparse
import csv
from collections import defaultdict
from math import ceil, isfinite
from pathlib import Path
from statistics import mean


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "MonthlyCharges-"
MIN_GROUP_SIZE = 30
BILL_TOLERANCE = 10


def read_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            customer = {}
            for column, raw in row.items():
                if column.endswith("X"):
                    continue
                value = raw.strip()
                if value in ("", "?"):
                    customer[column] = None
                elif column[0].isupper():
                    customer[column] = float(value)
                else:
                    customer[column] = value
            if customer["churn"] in ("Yes", "No") and customer[MONTHLY] is not None:
                yield customer


def churn_rate(customers):
    return sum(customer["churn"] == "Yes" for customer in customers) / len(customers)


def describe_plan(contract, internet):
    service = "no internet service" if internet == "No" else internet.replace("_", " ")
    return f"{contract.replace('_', '-').capitalize()}, {service}"


def print_retention_priorities(customers):
    bills = sorted(customer[MONTHLY] for customer in customers)
    cutoff = bills[ceil(0.75 * len(bills)) - 1]
    groups = defaultdict(list)
    for customer in customers:
        contract, internet = customer["contract"], customer["internetService"]
        if customer[MONTHLY] >= cutoff and contract and internet:
            groups[contract, internet].append(customer)

    print("Which high-paying customers should John contact first?")
    print(f"High-paying means a monthly bill of ${cutoff:.2f} or more, roughly the top quarter.")
    print(f"Groups with at least {MIN_GROUP_SIZE} records, ranked by observed churn:")
    ranked = sorted(
        (plan for plan in groups if len(groups[plan]) >= MIN_GROUP_SIZE),
        key=lambda plan: (churn_rate(groups[plan]), mean(c[MONTHLY] for c in groups[plan])),
        reverse=True,
    )
    for index, plan in enumerate(ranked):
        group = groups[plan]
        left = sum(customer["churn"] == "Yes" for customer in group)
        average_bill = mean(customer[MONTHLY] for customer in group)
        print(f"  {describe_plan(*plan)}: ${average_bill:.2f}/month on average, "
              f"{left}/{len(group)} left ({left / len(group):.1%}).")
        if index == 0:
            active_ids = sorted(
                (c for c in group if c["churn"] == "No" and c["customerID"]),
                key=lambda c: (-c[MONTHLY], c["customerID"]),
            )
            if active_ids:
                examples = ", ".join(
                    f"{c['customerID']} (${c[MONTHLY]:.2f}/month)" for c in active_ids[:5]
                )
                print(f"    Start with these highest-billing accounts marked as retained: {examples}.")
                print("    Confirm they are still active before outreach.")


def print_new_customer_estimate(customers, monthly_bill, contract, internet, example):
    print("\nHow likely is the new customer to leave in the next year?")
    if example:
        print("No customer profile was supplied, so this example uses a new signup.")
    print(f"Profile: {describe_plan(contract, internet)}, ${monthly_bill:.2f}/month.")
    # The source stores tenure as a symbolic field containing whole months.
    comparable = [
        c for c in customers
        if c["contract"] == contract
        and c["internetService"] == internet
        and c["tenure"] is not None
        and 0 <= int(c["tenure"]) <= 12
        and abs(c[MONTHLY] - monthly_bill) <= BILL_TOLERANCE
    ]
    if comparable:
        left = sum(c["churn"] == "Yes" for c in comparable)
        print(f"Among accounts with that plan and service, up to 12 months of tenure, "
              f"and bills within ${BILL_TOLERANCE} of this price, "
              f"{left} of {len(comparable)} were marked as having left ({left / len(comparable):.1%}).")
        if len(comparable) < MIN_GROUP_SIZE:
            print("There are few comparable records, so this percentage is uncertain.")
    else:
        print("There were no comparable accounts in the data.")
    print("The CSV has no dated follow-up or defined churn observation window. "
          "A 12-month probability cannot be estimated from these records.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--monthly-bill", type=float)
    parser.add_argument("--contract", choices=("Month_to_month", "One_year", "Two_year"))
    parser.add_argument("--internet", choices=("Fiber_optic", "DSL", "No"))
    args = parser.parse_args()
    profile = (args.monthly_bill, args.contract, args.internet)
    example = all(value is None for value in profile)
    if example:
        profile = (95.0, "Month_to_month", "Fiber_optic")
    elif any(value is None for value in profile):
        parser.error("provide --monthly-bill, --contract and --internet together")
    elif not isfinite(args.monthly_bill) or args.monthly_bill < 0:
        parser.error("--monthly-bill must be a finite, nonnegative amount")

    customers = list(read_customers())
    print_retention_priorities(customers)
    print_new_customer_estimate(customers, *profile, example)


if __name__ == "__main__":
    main()
