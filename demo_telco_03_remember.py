"""Summarize observed churn and identify a low-priority promotion segment."""

from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import quantiles

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def churn_rate(outcomes):
    return outcomes.has.get("Yes", 0) / outcomes.n


def describe_churn(outcomes):
    return f"{churn_rate(outcomes):.1%} ({outcomes.has.get('Yes', 0):,} of {outcomes.n:,})"


def upper_churn_estimate(outcomes):
    """Return the upper endpoint of a 95% Wilson interval for a churn rate."""
    rate, size = churn_rate(outcomes), outcomes.n
    z = 1.96
    adjustment = z**2 / size
    margin = z * sqrt((rate * (1 - rate) + adjustment / 4) / size)
    return (rate + adjustment / 2 + margin) / (1 + adjustment)


def main():
    rows = ezr.csv(str(DATA))
    header = next(rows)
    lines, charge, contract, internet, churn = (
        header.index(name)
        for name in ("multipleLines", "MonthlyCharges-", "contract", "internetService", "churn")
    )
    rows = list(rows)
    low_bill = quantiles(
        (row[charge] for row in rows if row[charge] != "?"), method="inclusive"
    )[0]

    by_lines = defaultdict(ezr.Sym)
    low_bill_groups = defaultdict(ezr.Sym)
    all_low_bills = ezr.Sym()
    for row in rows:
        outcome = row[churn]
        if outcome not in ("Yes", "No"):
            continue
        ezr.add(by_lines[row[lines]], outcome)
        if row[charge] != "?" and row[charge] <= low_bill:
            ezr.add(all_low_bills, outcome)
            if row[contract] != "?" and row[internet] != "?":
                ezr.add(low_bill_groups[row[contract], row[internet]], outcome)

    one_line, multiple_lines = by_lines["No"], by_lines["Yes"]
    difference = 100 * (churn_rate(multiple_lines) - churn_rate(one_line))
    print("Are customers with more lines less likely to switch?")
    print(f"  One phone line: {describe_churn(one_line)} left.")
    print(f"  Multiple phone lines: {describe_churn(multiple_lines)} left.")
    print(f"  No phone service: {describe_churn(by_lines['No_phone_service'])} left.")
    if difference == 0:
        print("  The two groups with phone service had the same observed churn rate.")
    else:
        answer = "No" if difference > 0 else "Yes"
        direction = "higher" if difference > 0 else "lower"
        print(f"  {answer}. Churn was {abs(difference):.1f} percentage points {direction} "
              "among customers with multiple lines.")
    print("  These figures compare existing customers. The effect of adding a line is unknown.")

    (term, service), best = min(
        low_bill_groups.items(), key=lambda group: upper_churn_estimate(group[1])
    )
    term_label = term.replace("_", "-").lower()
    service_label = "no internet service" if service == "No" else f"{service} internet service"
    print("\nWhich customers are the lowest priority for retention promotions?")
    print(f"  Customers paying at most ${low_bill:.2f} a month with a {term_label} "
          f"contract and {service_label}.")
    print(f"  In that group, {describe_churn(best)} left, compared with "
          f"{describe_churn(all_low_bills)} across all customers with bills that low.")
    print("  The bill cutoff is the 25th percentile. The comparison groups use contract")
    print("  length and internet service. To account for small groups, the ranking uses")
    print(f"  the high end of a 95% confidence interval ({upper_churn_estimate(best):.1%} here).")


if __name__ == "__main__":
    main()
