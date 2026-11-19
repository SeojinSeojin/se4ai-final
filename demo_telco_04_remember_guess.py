"""Prioritize retention outreach and estimate churn from comparable accounts."""

from collections import Counter, defaultdict
from math import ceil
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_PEERS = 30
NEW_CUSTOMER = {"tenure": 0, "contract": "Month_to_month", "internetService": "Fiber_optic"}


def tenure_band(months):
    if months == "?":
        return "unknown tenure"
    if months <= 3:
        return "0–3 months"
    if months <= 12:
        return "4–12 months"
    if months <= 24:
        return "13–24 months"
    return "25+ months"


def peer_keys(account):
    contract = account["contract"]
    tenure = tenure_band(account["tenure"])
    return (
        (contract, tenure, account["internetService"]),
        (contract, tenure),
        (contract,),
        (),
    )


def estimate(account, cohorts, exclude_self=False):
    for key in peer_keys(account):
        counts = cohorts[key]
        churned = counts["Yes"] - (exclude_self and account["churn"] == "Yes")
        size = counts["Yes"] + counts["No"] - exclude_self
        if size >= MIN_PEERS or not key:
            return churned / size, churned, size, key


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    # Keep IDs for outreach and use the churn flag only as an outcome.
    table = ezr.Tbl(
        [[{"customerID": "customerIDX", "churn": "churn!"}.get(name, name)
          for name in names]]
        + [[value if value != "" else "?" for value in row] for row in source]
    )
    accounts = [dict(zip(names, row)) for row in table.rows]
    labeled = [account for account in accounts if account["churn"] in ("Yes", "No")]
    cohorts = defaultdict(Counter)
    for account in labeled:
        for key in peer_keys(account):
            cohorts[key][account["churn"]] += 1

    active = [
        account for account in labeled
        if account["churn"] == "No" and account["MonthlyCharges-"] != "?"
    ]
    bills = sorted((account["MonthlyCharges-"] for account in active), reverse=True)
    cutoff = bills[ceil(len(bills) / 10) - 1]
    candidates = [
        (estimate(account, cohorts, exclude_self=True), account)
        for account in active if account["MonthlyCharges-"] >= cutoff
    ]
    candidates.sort(key=lambda item: (-item[0][0], -item[1]["MonthlyCharges-"],
                                      item[1]["customerID"]))

    print("Which high-paying customers should John contact first?")
    print(f"Start with these accounts from the top 10% by monthly bill "
          f"(${cutoff:,.2f} or more), among customers recorded as staying.")
    print("Ranked by observed churn among peers, then by monthly bill.")
    print("Peers are matched on contract, tenure band and internet service where "
          "at least 30 comparisons are available.")
    print()
    print(f"{'Customer ID':<14} {'Monthly bill':>12} {'Peer churn':>11} {'Peers who left':>16}")
    for (rate, churned, size, _), account in candidates[:10]:
        bill = f"${account['MonthlyCharges-']:,.2f}"
        print(f"{account['customerID']:<14} {bill:>12} "
              f"{rate:>10.1%} {f'{churned}/{size}':>16}")

    rate, churned, size, key = estimate(NEW_CUSTOMER, cohorts)
    profile = ", ".join(str(value).replace("_", " ") for value in key) or "all accounts"
    print("\nHow likely is a new customer to leave within a year?")
    example = ", ".join(str(value).replace("_", " ") for value in peer_keys(NEW_CUSTOMER)[0])
    print(f"Example profile: {example}.")
    print(f"Among comparable accounts ({profile}), {churned} of {size} "
          f"({rate:.1%}) were recorded as having left.")
    print("The file has no dated follow-up showing who left within 12 months of "
          "joining, so a one-year probability cannot be estimated from it. "
          "The peer rate is an early retention signal.")


if __name__ == "__main__":
    main()
