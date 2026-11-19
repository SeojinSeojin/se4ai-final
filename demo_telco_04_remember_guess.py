"""Prioritize retention outreach and estimate churn from comparable customers."""

import argparse
import csv
import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path
from statistics import quantiles


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
CONTRACTS = {"monthly": "Month_to_month", "annual": "One_year", "two-year": "Two_year"}
MIN_PEERS = 30


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            customer_id = row["customerID"].strip()
            contract = row["contract"].strip()
            tenure = row["tenure"].strip()
            bill = row["MonthlyCharges-"].strip()
            churn = row["churn"].strip()
            if any(value in ("", "?") for value in (customer_id, contract, tenure, bill)):
                continue
            if churn in ("Yes", "No"):
                # Tenure is symbolic in the MOOT header, but encodes months.
                yield customer_id, contract, int(tenure), float(bill), churn == "Yes"


def peer_keys(contract, tenure, bill, cutoffs):
    tenure_band = bisect_left((3, 12, 24), tenure)
    bill_band = bisect_right(cutoffs, bill)
    return (
        (contract, tenure_band, bill_band),
        (contract, tenure_band),
        (contract,),
        (),
    )


def estimate(counts, keys):
    for key in keys:
        left, total = counts.get(key, (0, 0))
        if total >= MIN_PEERS or not key:
            return left / total, left, total, len(key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", choices=CONTRACTS, default="monthly")
    parser.add_argument("--tenure", type=int, default=0, help="Completed months of service")
    parser.add_argument("--bill", type=float, default=90.0, help="Monthly bill in dollars")
    args = parser.parse_args()
    if args.tenure < 0 or args.bill < 0 or not math.isfinite(args.bill):
        parser.error("tenure and monthly bill must be finite and nonnegative")

    customers = list(read_customers())
    cutoffs = quantiles([bill for _, _, _, bill, _ in customers], n=4, method="inclusive")
    counts = defaultdict(lambda: [0, 0])
    for _, contract, tenure, bill, left in customers:
        for key in peer_keys(contract, tenure, bill, cutoffs):
            counts[key][0] += left
            counts[key][1] += 1

    premium = cutoffs[-1]
    candidates = []
    for customer_id, contract, tenure, bill, left in customers:
        if not left and bill >= premium:
            rate, _, peers, _ = estimate(counts, peer_keys(contract, tenure, bill, cutoffs))
            candidates.append((bill * rate, customer_id, bill, rate, peers))

    print("1. Which high-paying customers should we contact first?")
    print(f"Start with these 10 accounts among customers recorded as staying "
          f"and paying about ${premium:,.2f}/month or more (the top quarter).")
    print("The order balances monthly bill and churn risk by multiplying the two.")
    print(f"{'Customer ID':<14} {'Monthly bill':>12} {'Peer churn':>12} {'Peers':>7}")
    for _, customer_id, bill, rate, peers in sorted(candidates, reverse=True)[:10]:
        monthly_bill = f"${bill:,.2f}"
        print(f"{customer_id:<14} {monthly_bill:>12} {rate:>12.1%} {peers:>7}")
    print("Check that these accounts are still active before contacting them.")

    contract = CONTRACTS[args.contract]
    rate, left, total, match = estimate(counts, peer_keys(contract, args.tenure, args.bill, cutoffs))
    match_description = (
        "the full dataset",
        "customers with the same contract type",
        "customers with the same contract type and a similar tenure",
        "customers with the same contract type, similar tenure and a similar bill",
    )
    print("\n2. How likely is the new customer to leave in the next year?")
    print(f"Profile scored (example defaults unless overridden): "
          f"{contract.lower().replace('_', '-')}, {args.tenure} completed months, "
          f"${args.bill:,.2f}/month.")
    print(f"Observed churn was {rate:.1%} ({left:,} out of {total:,}) among "
          f"{match_description[match]}.")
    print("The file has no dated follow-up. This peer rate is a rough risk indicator, "
          "and the chance of leaving within the next 12 months cannot be estimated from this file.")
    print("To score a specific customer, pass --contract, --tenure and --bill.")


if __name__ == "__main__":
    main()
