"""Find high-paying retention candidates and estimate churn for an example."""
from collections import defaultdict
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
CONTACT_LIMIT = 10
PRIOR_WEIGHT = 20


def peer_group(contract, tenure, monthly_charge):
    """Group accounts by contract, months with the company, and monthly bill."""
    tenure_band = "0–6" if tenure <= 6 else "7–12" if tenure <= 12 else "13+"
    bill_band = int(monthly_charge // 25)
    return contract, tenure_band, bill_band


def risk(outcomes, baseline, exclude=None):
    """Estimate a rate, pulling small groups toward the overall churn rate."""
    count = outcomes.n - (exclude is not None)
    left = outcomes.has.get("Yes", 0) - (exclude == "Yes")
    return (left + PRIOR_WEIGHT * baseline) / (count + PRIOR_WEIGHT)


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    fields = ("customerID", "contract", "tenure", "MonthlyCharges-", "churn")
    indices = [header.index(field) for field in fields]
    # Project only the fields used below. This also avoids blank TotalCharges.
    table = ezr.Tbl([
        ["customerIDX", "contract", "tenure", "MonthlyCharges-", "churn!"],
        *([row[index] for index in indices] for row in source),
    ])
    groups = defaultdict(ezr.Sym)
    accounts = []
    for customer_id, contract, tenure, monthly_charge, churn in table.rows:
        if churn not in ("Yes", "No") or "?" in (contract, tenure, monthly_charge):
            continue
        group = peer_group(contract, tenure, monthly_charge)
        ezr.add(groups[group], churn)
        accounts.append((customer_id, monthly_charge, churn, group))

    total = len(accounts)
    left = sum(churn == "Yes" for _, _, churn, _ in accounts)
    baseline = left / total

    bills = sorted(bill for _, bill, _, _ in accounts)
    high_bill = bills[3 * total // 4]
    candidates = []
    for customer_id, bill, churn, group in accounts:
        if churn == "No" and bill >= high_bill:
            # Keep the account's own outcome out of both rate calculations.
            estimate = risk(groups[group], left / (total - 1), exclude=churn)
            candidates.append((estimate, bill, customer_id))
    candidates.sort(key=lambda account: (-account[0], -account[1], account[2]))

    print("1. Which high-paying customers should we contact first?")
    print(f"Start with these {CONTACT_LIMIT} accounts. They were listed as staying in")
    print(f"the file and pay at least ${high_bill:,.2f}/month, the top-quarter cutoff.")
    print("Within that group, contact the highest estimated churn risks first.")
    print(f"{'Customer ID':<15} {'Monthly bill':>12} {'Churn estimate':>16}")
    for estimate, bill, customer_id in candidates[:CONTACT_LIMIT]:
        print(f"{customer_id:<15} ${bill:>11,.2f} {estimate:>15.0%}")

    contract, tenure, bill = "Month_to_month", 1, 85.00
    peers = groups[peer_group(contract, tenure, bill)]
    estimate = risk(peers, baseline)
    print("\n2. How likely is a new customer to leave in the next year?")
    print(f"Example new customer: month-to-month, {tenure} month with us, ${bill:.2f}/month.")
    print(f"Estimated churn risk: {estimate:.0%}, using {peers.n:,} similar accounts")
    print(f"and the overall churn rate of {baseline:.0%}.")
    print("The file gives churn status without a dated follow-up window, so this")
    print("estimate is a guide to relative risk. A 12-month probability needs")
    print("12 months of follow-up data.")


if __name__ == "__main__":
    main()
