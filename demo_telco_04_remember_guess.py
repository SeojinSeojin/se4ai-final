"""Rank retention calls and estimate churn for an example new customer."""

from collections import Counter
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PRIOR_WEIGHT = 10
CALL_BUDGET = 10


def peer_group(tenure, contract, internet):
    """Group customers by tenure in months, contract, and internet service."""
    if tenure == "?":
        tenure_band = "unknown"
    elif tenure <= 3:
        tenure_band = "0–3 months"
    elif tenure <= 12:
        tenure_band = "4–12 months"
    else:
        tenure_band = "over 12 months"
    return tenure_band, contract, internet


def churn_rate(group, totals, churns, overall_rate, own_label=None):
    """Smooth small groups toward the overall rate, excluding the scored row."""
    count = totals[group] - (own_label is not None)
    left = churns[group] - (own_label == "Yes")
    return (left + PRIOR_WEIGHT * overall_rate) / (count + PRIOR_WEIGHT)


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    customer = names.index("customerID")
    tenure = names.index("tenure")
    contract = names.index("contract")
    internet = names.index("internetService")
    monthly = names.index("MonthlyCharges-")
    churn = names.index("churn")

    # Give the identifier and outcome their roles for this analysis.
    headers = names.copy()
    headers[customer] += "X"
    headers[churn] += "!"
    table = ezr.Tbl([headers])
    for row in source:
        ezr.addRow(table, ["?" if value == "" else value for value in row])

    def group_for(row):
        return peer_group(row[tenure], row[contract], row[internet])

    labeled = [row for row in table.rows if row[churn] in ("Yes", "No")]
    totals = Counter(group_for(row) for row in labeled)
    churns = Counter(group_for(row) for row in labeled if row[churn] == "Yes")
    total_left = sum(churns.values())
    overall = total_left / len(labeled)

    prospects = []
    for row in table.rows:
        label = row[churn]
        if label == "Yes" or row[monthly] == "?":
            continue
        own_label = label if label == "No" else None
        baseline = total_left / (len(labeled) - (own_label is not None))
        risk = churn_rate(group_for(row), totals, churns, baseline, own_label)
        prospects.append((row[monthly] * risk, row[customer], row[monthly], risk))

    print("Who should we call first?")
    print("Start with these 10 customers who aren’t marked as having left.")
    print("We rank them by monthly bill multiplied by estimated churn risk,")
    print("so a customer moves up the list when both their bill and risk are high.")
    print(f"{'Customer ID':<15} {'Monthly bill':>13} {'Churn risk':>12} {'Bill × risk':>13}")
    for priority, identifier, bill, risk in sorted(prospects, reverse=True)[:CALL_BUDGET]:
        print(f"{identifier:<15} ${bill:>12,.2f} {risk:>11.1%} ${priority:>12,.2f}")

    # No new customer's details were supplied. Use an explicit example profile.
    example = peer_group(1, "Month_to_month", "Fiber_optic")
    risk = churn_rate(example, totals, churns, overall)
    print("\nHow likely is a new customer to leave in the next year?")
    print("Example customer: one month with us, month-to-month contract, fiber internet.")
    print(f"Estimated churn risk: {risk:.1%}. In the data, {churns[example]} of")
    print(f"{totals[example]} similar customers were marked as having left.")
    print(f"The estimate adjusts for group size using the overall churn rate of {overall:.1%}.")
    print("The file gives churn status without dates or a 12-month follow-up.")
    print("Use this estimate as a risk signal. A one-year probability needs dated outcomes.")


if __name__ == "__main__":
    main()
