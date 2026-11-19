"""Prioritize retention outreach and estimate churn from comparable accounts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
FEATURES = ("contract", "tenure", "internetService", "MonthlyCharges-")
MIN_PEERS = 30
SHORTLIST_SIZE = 10


def profile(contract, tenure, internet, monthly):
    """Group tenure in months and monthly bills in dollars."""
    tenure_band = "?" if tenure == "?" else sum(tenure >= edge for edge in (6, 12, 24, 48))
    bill_band = "?" if monthly == "?" else sum(monthly >= edge for edge in (50, 75, 100))
    return contract, tenure_band, internet, bill_band


def cohorts(key):
    contract, tenure, internet, _ = key
    return key, (contract, tenure, internet), (contract, tenure), (contract,), ()


def churn_estimate(history, key, exclude=None):
    """Use the smallest cohort with enough labeled peers."""
    for cohort in cohorts(key):
        counts = history[cohort]
        total = counts["Yes"] + counts["No"] - (exclude is not None)
        churned = counts["Yes"] - (exclude == "Yes")
        if total >= MIN_PEERS or (not cohort and total):
            return churned / total, churned, total, len(cohort)
    raise ValueError("No labeled accounts are available for comparison")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--contract", choices=("Month_to_month", "One_year", "Two_year"),
                        default="Month_to_month")
    parser.add_argument("--tenure", type=int, default=3, help="Months as a customer")
    parser.add_argument("--internet", choices=("DSL", "Fiber_optic", "No"), default="Fiber_optic")
    parser.add_argument("--monthly", type=float, default=95.0, help="Monthly bill in dollars")
    args = parser.parse_args()

    source = ezr.csv(str(DATA))
    names = next(source)
    # Assign local column roles without changing the source file.
    header = [{"customerID": "customerIDX", "churn": "churn!"}.get(name, name)
              for name in names]
    table = ezr.Tbl(chain((header,), (["?" if cell == "" else cell for cell in row]
                                      for row in source)))
    positions = {name: names.index(name) for name in (*FEATURES, "customerID", "churn")}
    history = defaultdict(Counter)
    candidates = []
    for row in table.rows:
        label = row[positions["churn"]]
        if label not in ("Yes", "No"):
            continue
        key = profile(*(row[positions[name]] for name in FEATURES))
        for cohort in cohorts(key):
            history[cohort][label] += 1
        bill = row[positions["MonthlyCharges-"]]
        if label == "No" and isinstance(bill, (float, int)):
            candidates.append((row[positions["customerID"]], bill, key))

    ranked = []
    for account, bill, key in candidates:
        risk, _, peers, _ = churn_estimate(history, key, exclude="No")
        ranked.append((bill * risk, bill, risk, account, peers))
    ranked.sort(key=lambda item: (-item[0], -item[1], item[3]))

    print("Which high-paying customers should John contact first?")
    print("Start with these accounts recorded as having stayed. Confirm each is still active.")
    print("Priority is monthly bill multiplied by the share of similar accounts that left.")
    print(f"{'Account':<14}{'Monthly bill':>14}{'Peer churn':>13}{'Peers':>8}{'Priority':>12}")
    for score, bill, risk, account, peers in ranked[:SHORTLIST_SIZE]:
        monthly_bill = f"${bill:,.2f}"
        priority = f"${score:,.2f}"
        print(f"{account:<14}{monthly_bill:>14}{risk:>13.1%}{peers:>8}{priority:>12}")
    print("Each account is excluded from its own peer count.")

    print("\nHow likely is the new customer to leave in the next year?")
    print("The file has no dated follow-up or 12-month churn outcome, so it cannot answer that directly.")
    print(f"Profile used (editable via command-line options) — {args.contract.replace('_', ' ')}, "
          f"{args.tenure} months with us, {args.internet.replace('_', ' ')} internet, "
          f"${args.monthly:,.2f}/month.")
    key = profile(args.contract, args.tenure, args.internet, args.monthly)
    risk, churned, peers, matched = churn_estimate(history, key)
    comparison = ("across the full dataset", "with the same contract type",
                  "with the same contract type and tenure band",
                  "with the same contract type, tenure band and internet service",
                  "with the same contract type, tenure band, internet service and bill band")[matched]
    print(f"Historical comparison — {risk:.1%} ({churned} of {peers}) left among accounts "
          f"{comparison}.")


if __name__ == "__main__":
    main()
