"""Find high-bill outreach candidates and estimate churn for a new account."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROFILE_FIELDS = ("tenure", "contract", "internetService", "MonthlyCharges-")
PRIOR_WEIGHT = 20
SHORTLIST_SIZE = 10


def read_accounts():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        columns = [
            name for name in reader.fieldnames if not name.endswith("X")
        ]
        for raw in reader:
            account = {}
            for name in columns:
                value = raw[name].strip()
                if value in {"", "?"}:
                    account[name] = None
                else:
                    account[name] = float(value) if name[0].isupper() else value
            if account["churn"] in {"Yes", "No"}:
                yield account


def profile_keys(account):
    tenure, contract, internet, bill = (account[name] for name in PROFILE_FIELDS)
    # This file labels tenure as symbolic. Its values represent elapsed months.
    if tenure is not None:
        months = int(tenure)
        tenure = sum(months > upper for upper in (12, 24, 48))
    values = (tenure, contract, internet, None if bill is None else int(bill // 25))
    yield ()
    for length, value in enumerate(values, start=1):
        if value is None:
            break
        yield values[:length]


def build_counts(accounts):
    counts = defaultdict(lambda: [0, 0])
    for account in accounts:
        for key in profile_keys(account):
            counts[key][0] += 1
            counts[key][1] += account["churn"] == "Yes"
    return counts


def estimate(account, counts, exclude_self=False):
    """Blend narrow groups with broader groups when few matches are available."""
    risk = 0.0
    matches = 0
    for key in profile_keys(account):
        total, left = counts.get(key, (0, 0))
        if exclude_self:
            total -= 1
            left -= account["churn"] == "Yes"
        if not total:
            break
        if key:
            risk = (left + PRIOR_WEIGHT * risk) / (total + PRIOR_WEIGHT)
        else:
            risk = left / total
        matches = total
    return risk, matches


def money(value):
    try:
        amount = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("enter a monthly bill in dollars") from None
    if not math.isfinite(amount) or amount < 0:
        raise argparse.ArgumentTypeError("enter a finite, nonnegative monthly bill")
    return amount


def main():
    accounts = list(read_accounts())
    parser = argparse.ArgumentParser(description=__doc__)
    contract_options = sorted({row["contract"] for row in accounts if row["contract"]})
    internet_options = sorted({
        row["internetService"] for row in accounts if row["internetService"]
    })
    parser.add_argument("--contract", choices=contract_options, default="Month_to_month")
    parser.add_argument("--internet", choices=internet_options, default="Fiber_optic")
    parser.add_argument("--monthly-charges", type=money, default=90.0)
    args = parser.parse_args()

    counts = build_counts(accounts)
    active = [
        row for row in accounts
        if row["churn"] == "No" and row["MonthlyCharges-"] is not None
    ]
    bills = sorted(row["MonthlyCharges-"] for row in active)
    cutoff = bills[math.ceil(0.75 * len(bills)) - 1]
    candidates = [
        (estimate(row, counts, exclude_self=True)[0], row["MonthlyCharges-"],
         row["customerID"])
        for row in active if row["MonthlyCharges-"] >= cutoff
    ]
    candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))

    print("1. Which high-paying customers should we contact first?")
    print(f"   Start with customers recorded as staying who pay at least ${cutoff:.2f}")
    print("   per month (the top quarter of bills, including ties at the cutoff).")
    print("   Within that group, contact the highest estimated churn risks first.")
    print("   Risk uses past churn among similar accounts, excluding the account itself.")
    print()
    print(f"   {'Customer ID':<15} {'Monthly bill':>12} {'Churn risk score':>17}")
    for risk, bill, customer_id in candidates[:SHORTLIST_SIZE]:
        print(f"   {customer_id:<15} ${bill:>11.2f} {risk:>16.1%}")

    new_account = dict(zip(PROFILE_FIELDS, (
        "0", args.contract, args.internet, args.monthly_charges
    )))
    risk, matches = estimate(new_account, counts)
    print()
    print("2. How likely is a new customer to leave within a year?")
    print(f"   New-customer scenario: {args.contract.replace('_', ' ').lower()}, "
          f"{args.internet.replace('_', ' ')}, ${args.monthly_charges:.2f}/month.")
    print(f"   The estimated churn risk is {risk:.0%}, based on past accounts with")
    print(f"   up to 12 months of tenure ({matches:,} records in the closest group used).")
    print("   Use this as a rough risk indicator. The file records churn status")
    print("   at a snapshot and lacks the follow-up needed for a 12-month probability.")
    print("   Pass --help to see how to supply a different new-customer profile.")


if __name__ == "__main__":
    main()
