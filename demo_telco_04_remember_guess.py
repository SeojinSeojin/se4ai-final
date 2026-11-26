"""Rank retention prospects and estimate churn from comparable accounts."""

import argparse
import csv
import math
from collections import Counter
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "MonthlyCharges-"
# Use the customer's current plan and bill, without account IDs or lifetime spend.
PROFILE_FIELDS = ("contract", "internetService", MONTHLY)


def read_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            customer = {}
            for name, value in row.items():
                if name.endswith("X"):
                    continue
                value = value.strip()
                if value in ("", "?"):
                    customer[name] = None
                elif name[0].isupper():
                    customer[name] = float(value)
                else:
                    customer[name] = value
            yield customer


def profile(customer):
    contract, internet, monthly = (customer[field] for field in PROFILE_FIELDS)
    # $25 bands keep the comparison interpretable.
    return contract, internet, None if monthly is None else int(monthly // 25)


def estimate(key, cohorts, exclude_current=False):
    """Use the most specific cohort with at least 30 labeled records."""
    contract, internet, band = key
    for candidate in (key, (contract, internet, None),
                      (contract, None, None), (None, None, None)):
        counts = cohorts.get(candidate, {})
        total = sum(counts.values()) - int(exclude_current)
        if total >= 30:
            return counts.get("Yes", 0) / total, total, candidate
    raise ValueError("Too few labeled accounts to estimate churn.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", help="e.g. Month_to_month")
    parser.add_argument("--internet", help="e.g. Fiber_optic")
    parser.add_argument("--monthly", type=float, help="monthly bill in dollars")
    args = parser.parse_args()
    supplied = (args.contract, args.internet, args.monthly)
    example = all(value is None for value in supplied)
    if not example and any(value is None for value in supplied):
        parser.error("provide --contract, --internet and --monthly together")
    if example:
        supplied = ("Month_to_month", "Fiber_optic", 90.0)
    if not math.isfinite(supplied[2]) or supplied[2] < 0:
        parser.error("--monthly must be a finite, nonnegative amount")

    customers = [row for row in read_customers() if row["churn"] in ("Yes", "No")]
    if not example:
        for field, value in zip(PROFILE_FIELDS[:2], supplied[:2]):
            if value not in {row[field] for row in customers}:
                parser.error(f"unknown {field} value {value!r}; use the CSV spelling")

    cohorts = {}
    for row in customers:
        contract, internet, band = profile(row)
        keys = {(contract, internet, band), (contract, internet, None),
                (contract, None, None), (None, None, None)}
        for key in keys:
            cohorts.setdefault(key, Counter())[row["churn"]] += 1

    active = [row for row in customers if row["churn"] == "No"
              and row[MONTHLY] is not None]
    bills = sorted(row[MONTHLY] for row in active)
    cutoff = bills[math.ceil(0.75 * len(bills)) - 1]
    ranked = []
    for row in active:
        monthly = row[MONTHLY]
        if monthly >= cutoff:
            risk, _, _ = estimate(profile(row), cohorts, exclude_current=True)
            ranked.append((monthly * risk, risk, monthly, row["customerID"]))

    print("Which high-paying customers should John contact first?")
    print(f"Among accounts marked as stayed, the top quarter starts at ${cutoff:.2f}/month.")
    print("These 10 rank highest by monthly bill × estimated churn risk.")
    print(f"{'Customer ID':<16} {'Monthly bill':>13} {'Churn risk':>12}")
    for _, risk, monthly, customer_id in sorted(ranked, reverse=True)[:10]:
        print(f"{customer_id:<16} ${monthly:>12.2f} {risk:>11.1%}")

    print("\nHow likely is the new customer to leave in the next year?")
    if example:
        print("No new-customer details were supplied. Here is a worked example.")
    contract, internet, monthly = supplied
    print(f"{contract.replace('_', ' ')} contract, {internet.replace('_', ' ')} internet, "
          f"${monthly:.2f}/month.")
    key = profile(dict(zip(PROFILE_FIELDS, supplied)))
    risk, total, (matched_contract, matched_internet, band) = estimate(key, cohorts)
    criteria = []
    if matched_contract is not None:
        criteria.append(f"{matched_contract.replace('_', ' ')} contract")
    if matched_internet is not None:
        criteria.append(f"{matched_internet.replace('_', ' ')} internet")
    if band is not None:
        criteria.append(f"${band * 25} to under ${(band + 1) * 25}/month")
    group = ", ".join(criteria) if criteria else "all labeled accounts"
    print(f"{risk:.1%} of the {total:,} records in the comparison group showed churn.")
    print(f"Comparison group: {group}.")
    print("The CSV has no dated churn events or one-year follow-up, so it cannot "
          "support a next-year probability. The observed churn rate is a risk indicator.")
    if example:
        print("To score a specific customer, pass --contract, --internet and --monthly.")


if __name__ == "__main__":
    main()
