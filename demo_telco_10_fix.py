"""Use historical churn comparisons to prioritize two retention offers."""

from collections import defaultdict

import ezr
from demo_telco_03_remember import churn_rate
from demo_telco_04_remember_guess import DATA


MONTHLY = "Month_to_month"
ANNUAL = "One_year"
INTERNET = {"DSL": "DSL", "Fiber_optic": "Fiber", "No": "No internet"}
MIN_ACCOUNTS = 20


def churn_comparison(customers, field, before, after):
    """Compare churn within internet types and three-month tenure bands."""
    groups = defaultdict(lambda: (ezr.Sym(), ezr.Sym()))
    for row in customers:
        value = row[field]
        if value in (before, after):
            key = row["internetService"], (row["tenure"] - 1) // 3
            ezr.add(groups[key][value == after], row["churn"])

    eligible = sum(left.n for left, _ in groups.values())
    pairs = [(left, right) for left, right in groups.values() if left.n and right.n]
    matched = sum(left.n for left, _ in pairs)
    peers = sum(right.n for _, right in pairs)
    if not matched:
        return None
    baseline = sum(left.n * churn_rate(left) for left, _ in pairs) / matched
    comparison = sum(left.n * churn_rate(right) for left, right in pairs) / matched
    return baseline, comparison, matched, peers, eligible


def report(label, result):
    baseline, comparison, matched, peers, eligible = result
    gap = 100 * (baseline - comparison)
    change = "lower" if gap >= 0 else "higher"
    print(f"  {label} — {baseline:.1%} vs {comparison:.1%} churn "
          f"({abs(gap):.1f} percentage points {change} with the comparison option).")
    print(f"    Compared {matched:,} of {eligible:,} eligible monthly accounts "
          f"with {peers:,} historical comparison accounts.")


def main():
    source = ezr.csv(DATA)
    header = next(source)
    customers = []
    for values in source:
        row = dict(zip(header, values))
        if (row["churn"] in ("Yes", "No") and row["internetService"] in INTERNET
                and row["tenure"] != "?" and row["tenure"] > 0):
            customers.append(row)

    print("Historical churn comparisons use the same internet type and three-month "
          "tenure band, weighted to reflect the comparable monthly customers.")

    print("\n1. Free tech support for monthly customers in their first year")
    first_year = [row for row in customers if row["contract"] == MONTHLY
                  and row["tenure"] <= 12 and row["internetService"] != "No"]
    support = churn_comparison(first_year, "techSupport", "No", "Yes")
    if support:
        report("Without support vs with support", support)
    else:
        print("  No comparable accounts with and without tech support.")

    print("\n2. Where to test a discount for switching to a one-year contract")
    print(f"  Ranked by the largest historical churn gap, with at least "
          f"{MIN_ACCOUNTS} comparable accounts on each contract.")
    segments = defaultdict(list)
    for row in customers:
        if row["contract"] in (MONTHLY, ANNUAL):
            segments[row["internetService"], (row["tenure"] - 1) // 12].append(row)

    ranked = []
    for (internet, year), rows in segments.items():
        result = churn_comparison(rows, "contract", MONTHLY, ANNUAL)
        if result and min(result[2], result[3]) >= MIN_ACCOUNTS:
            ranked.append((result[0] - result[1], internet, year, result))
    for _, internet, year, result in sorted(ranked, reverse=True):
        report(f"{INTERNET[internet]}, months {12 * year + 1}–{12 * (year + 1)}", result)
    if not ranked:
        print("  No segments met the comparison threshold.")

    print("\nThese gaps come from customers' existing service and contract choices. "
          "The actual drop from either offer is unknown. A small randomized pilot "
          "can measure it by comparing churn among customers offered the deal "
          "with churn among customers who receive the usual terms.")


if __name__ == "__main__":
    main()
