"""Rank high-paying accounts and estimate churn from similar historical accounts."""

import argparse
import csv
import math
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PRIOR_WEIGHT = 20


def load_accounts():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        headers = {
            name.rstrip("+-"): name
            for name in reader.fieldnames
            if not name.endswith("X")
        }
        accounts = []
        for raw in reader:
            account = {}
            for name, header in headers.items():
                value = raw[header].strip()
                if value in {"", "?"}:
                    account[name] = None
                else:
                    account[name] = float(value) if header[0].isupper() else value
            accounts.append(account)
    return accounts


def cohort(account):
    contract = account["contract"]
    # The file encodes tenure as a symbolic column, but its values are months.
    tenure = account["tenure"]
    months = int(tenure) if tenure is not None else None
    charge = account["MonthlyCharges"]
    tenure_band = (
        None if months is None else
        sum(months >= boundary for boundary in (6, 12, 24, 48))
    )
    charge_band = None if charge is None else int(charge // 20)
    return contract, tenure_band, charge_band


def cohort_keys(profile):
    contract, tenure_band, charge_band = profile
    yield ()
    if contract is not None:
        yield (contract,)
        if tenure_band is not None:
            yield (contract, tenure_band)
            if charge_band is not None:
                yield profile


def estimate(counts, departures, profile, own_outcome=None):
    """Smooth each narrower cohort toward the rate from its broader group."""
    keys = iter(cohort_keys(profile))
    base = next(keys)
    excluded = int(own_outcome is not None)
    left = int(own_outcome == "Yes")
    risk = (departures[base] - left) / (counts[base] - excluded)
    sample_size = counts[base] - excluded
    for key in keys:
        size = counts[key] - excluded
        risk = (departures[key] - left + PRIOR_WEIGHT * risk) / (size + PRIOR_WEIGHT)
        if size:
            sample_size = size
    return risk, sample_size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", default="Month_to_month",
                        choices=("Month_to_month", "One_year", "Two_year"))
    parser.add_argument("--tenure", type=int, default=3, help="Months as a customer")
    parser.add_argument("--monthly-charge", type=float, default=95,
                        help="Monthly bill in dollars")
    args = parser.parse_args()
    if args.tenure < 0 or not math.isfinite(args.monthly_charge) or args.monthly_charge < 0:
        parser.error("tenure and monthly charge must be finite and nonnegative")

    accounts = load_accounts()
    counts, departures = Counter(), Counter()
    for account in accounts:
        if account["churn"] in {"Yes", "No"}:
            for key in cohort_keys(cohort(account)):
                counts[key] += 1
                departures[key] += account["churn"] == "Yes"

    active = [
        account for account in accounts
        if account["churn"] == "No" and account["MonthlyCharges"] is not None
    ]
    charges = sorted((account["MonthlyCharges"] for account in active), reverse=True)
    cutoff = charges[math.ceil(len(charges) / 4) - 1]
    ranked = []
    for account in active:
        charge = account["MonthlyCharges"]
        if charge >= cutoff:
            risk, _ = estimate(counts, departures, cohort(account), account["churn"])
            ranked.append((risk, charge, account["customerID"]))
    ranked.sort(key=lambda entry: (-entry[0], -entry[1], entry[2]))

    print("Which high-paying customers should we contact first?")
    print(f"These 10 accounts have the highest estimated churn risk among the top")
    print(f"quarter by monthly bill (at least ${cutoff:,.2f}), including ties at the cutoff.")
    print("The list covers customers recorded as still with the company.")
    print(f"{'Customer ID':<16} {'Monthly bill':>12} {'Churn estimate':>16}")
    for risk, charge, customer_id in ranked[:10]:
        print(f"{customer_id:<16} {f'${charge:,.2f}':>12} {risk:>15.1%}")
    print("Estimates compare customers on contract type, tenure and monthly bill.")
    print("Each ranked customer's own outcome is excluded from their estimate.")

    new_customer = {
        "contract": args.contract,
        "tenure": args.tenure,
        "MonthlyCharges": args.monthly_charge,
    }
    risk, size = estimate(counts, departures, cohort(new_customer))
    print("\nHow likely is the new customer to leave in the next year?")
    print(f"Profile used: {args.contract.replace('_', ' ').lower()} contract, "
          f"{args.tenure} months with us, ${args.monthly_charge:,.2f} per month.")
    print(f"Estimated churn risk is {risk:.1%}, based on a group of {size:,} historical")
    print("accounts and adjusted using rates from broader groups.")
    print("The file gives no dates or follow-up period for churn, so it cannot establish")
    print("a 12-month probability. Use the estimate as a signal for prioritizing outreach.")
    print("Run with --help to enter a different customer profile.")


if __name__ == "__main__":
    main()
