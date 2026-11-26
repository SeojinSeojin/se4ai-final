"""Prioritize retention outreach using historical churn among similar accounts."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import quantiles

DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
BILL = "MonthlyCharges-"
CONTRACTS = {"month-to-month": "Month_to_month", "one-year": "One_year",
             "two-year": "Two_year"}
MIN_PEERS = 50


def read_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if row["churn"] not in {"Yes", "No"}:
                continue
            customer = {}
            for name, raw in row.items():
                if name.endswith("X"):
                    continue
                value = raw.strip()
                if value in {"", "?"}:
                    customer[name] = None
                else:
                    customer[name] = float(value) if name[0].isupper() else value
            yield customer


def groups(tenure, contract, bill, cutoff):
    # This dataset stores lowercase tenure as text containing a month count.
    year = None if tenure is None else min(int(tenure) // 12, 3)
    high_bill = None if bill is None else bill >= cutoff
    return dict.fromkeys([
        (year, contract, high_bill),
        (year, contract, None),
        (year, None, high_bill),
        (year, None, None),
    ])


def peer_churn(keys, counts, exclude_self=False):
    for key in keys:
        peers, left = counts.get(key, (0, 0))
        peers -= exclude_self  # Outreach candidates were recorded as staying.
        if peers >= MIN_PEERS:
            return left / peers, left, peers, key
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", choices=CONTRACTS, help="New customer's contract")
    parser.add_argument("--monthly-bill", type=float, help="New customer's monthly bill")
    args = parser.parse_args()

    customers = list(read_customers())
    active = [row for row in customers if row["churn"] == "No" and row[BILL] is not None]
    cutoff = quantiles([row[BILL] for row in active], n=4, method="inclusive")[2]
    baseline = sum(row["churn"] == "Yes" for row in customers) / len(customers)

    counts = defaultdict(lambda: [0, 0])
    for row in customers:
        for key in groups(row["tenure"], row["contract"], row[BILL], cutoff):
            counts[key][0] += 1
            counts[key][1] += row["churn"] == "Yes"

    shortlist = []
    for row in active:
        bill = row[BILL]
        if bill < cutoff:
            continue
        keys = groups(row["tenure"], row["contract"], bill, cutoff)
        result = peer_churn(keys, counts, exclude_self=True)
        if result and result[0] > baseline:
            risk, left, peers, _ = result
            shortlist.append((bill * risk, bill, row["customerID"], risk, left, peers))
    shortlist.sort(reverse=True)

    print("Which high-paying customers should we contact first?")
    print(f"{len(shortlist):,} accounts qualify. Here are the first {min(10, len(shortlist))}.")
    print(f"High-paying means a monthly bill of ${cutoff:.2f} or more, the top quarter "
          "among customers recorded as staying.")
    print(f"These accounts have above-average peer churn. Overall recorded churn was {baseline:.1%}.")
    print("Priority is monthly bill multiplied by the share of similar customers who left.")
    print("Peers are grouped by time with the company, contract and bill level when enough data is available.")
    print(f"{'Customer':<15} {'Monthly bill':>12} {'Peer churn':>12}")
    for _, bill, customer_id, risk, left, peers in shortlist[:10]:
        monthly_bill = f"${bill:.2f}"
        print(f"{customer_id:<15} {monthly_bill:>12} {risk:>11.1%}  ({left}/{peers} peers left)")

    print("\nHow likely is a new customer to leave in the next year?")
    keys = groups(0, CONTRACTS.get(args.contract), args.monthly_bill, cutoff)
    result = peer_churn(keys, counts)
    if result:
        risk, left, peers, (_, contract, bill_band) = result
        group = "accounts with under 12 months of service"
        if contract is not None:
            group += f" on {contract.replace('_', '-').lower()} contracts"
        if bill_band is not None:
            direction = "at or above" if bill_band else "below"
            group += f" with monthly bills {direction} ${cutoff:.2f}"
        if args.contract is None and args.monthly_bill is None:
            print("No customer profile was supplied, so the benchmark uses all early-tenure accounts.")
        print(f"{risk:.1%} of {group} were recorded as leaving ({left:,} of {peers:,}).")
    else:
        print("There are too few comparable accounts for a historical benchmark.")
    print("The snapshot lacks 12 months of follow-up from signup, so this benchmark "
          "cannot establish the chance of leaving within the next year.")


if __name__ == "__main__":
    main()
