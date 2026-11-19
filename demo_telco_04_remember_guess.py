"""Prioritize retention outreach using observed churn among similar accounts."""

import argparse
from pathlib import Path
from statistics import quantiles

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_PEERS = 30
SHORTLIST_SIZE = 10


def peer_groups(contract, internet, tenure):
    """Back off to broader groups when there are too few close peers."""
    tenure_band = "?" if tenure == "?" else sum(
        int(tenure) >= cutoff for cutoff in (3, 12, 24, 48)
    )
    return (
        (contract, internet, tenure_band),
        (contract, tenure_band),
        (contract,),
        (),
    )


def peer_rate(groups, counts, own_label=None):
    for group in groups:
        outcomes = counts[group].has if group in counts else {}
        left = outcomes.get("Yes", 0) - (own_label == "Yes")
        stayed = outcomes.get("No", 0) - (own_label == "No")
        size = left + stayed
        if size >= MIN_PEERS or not group:
            return left / size, left, size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", default="Month_to_month",
                        choices=("Month_to_month", "One_year", "Two_year"))
    parser.add_argument("--internet", default="Fiber_optic",
                        choices=("DSL", "Fiber_optic", "No"))
    parser.add_argument("--tenure", default=1, type=int, help="months since signup")
    args = parser.parse_args()
    if args.tenure < 0:
        parser.error("--tenure must be zero or greater")

    source = ezr.csv(str(DATA))
    header = next(source)
    columns = {
        name.rstrip("+-"): index for index, name in enumerate(header)
        if not name.endswith("X")
    }
    id_col, charge_col, churn_col, contract_col, internet_col, tenure_col = (
        columns[name] for name in
        ("customerID", "MonthlyCharges", "churn", "contract", "internetService", "tenure")
    )

    counts = {}
    active = []
    for row in source:
        outcome = row[churn_col]
        if outcome not in ("Yes", "No"):
            continue
        groups = peer_groups(row[contract_col], row[internet_col], row[tenure_col])
        for group in groups:
            if group not in counts:
                counts[group] = ezr.Sym()
            ezr.add(counts[group], outcome)
        if outcome == "No" and row[charge_col] not in ("?", ""):
            active.append((row[id_col], row[charge_col], groups))

    high_bill = quantiles([charge for _, charge, _ in active], n=4, method="inclusive")[2]
    shortlist = []
    for customer_id, charge, groups in active:
        if charge >= high_bill:
            rate, _, _ = peer_rate(groups, counts, own_label="No")
            shortlist.append((charge * rate, customer_id, charge, rate))
    shortlist.sort(key=lambda entry: (-entry[0], entry[1]))

    print("Which high-paying customers should we contact first?")
    print("Among accounts still active in the snapshot, the top quarter by monthly")
    print(f"bill starts at ${high_bill:,.2f}. The list ranks those accounts by monthly")
    print("bill multiplied by the share of similar customers who left. For each")
    print("account we leave its own result out of that churn calculation.")
    print(f"\n{'Customer ID':<16} {'Monthly bill':>14} {'Peer churn':>12}")
    for _, customer_id, charge, rate in shortlist[:SHORTLIST_SIZE]:
        bill = f"${charge:,.2f}"
        print(f"{customer_id:<16} {bill:>14} {rate:>12.1%}")

    print("\nHow likely is the new customer to leave in the next year?")
    print(f"Profile used (example by default): {args.contract.replace('_', ' ')} contract, "
          f"{args.internet.replace('_', ' ')} internet, {args.tenure} month(s) with us.")
    groups = peer_groups(args.contract, args.internet, args.tenure)
    rate, left, size = peer_rate(groups, counts)
    print(f"In the sample, {left:,} of {size:,} similar customers ({rate:.1%}) left "
          "in the month covered by the churn label.")
    print("The file gives a one-month snapshot. A next-year probability would")
    print("require following comparable customers over 12 months.")


if __name__ == "__main__":
    main()
