"""Estimate churn differences for two retention offers using the telco CSV."""

from collections import defaultdict
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "Month_to_month"
ANNUAL = "One_year"
MIN_GROUP = 30
MIN_COVERAGE = 0.80
INTERNET_LABELS = {"DSL": "DSL", "Fiber_optic": "Fiber", "No": "No internet"}


def load_customers():
    fields = (
        "tenure", "internetService", "partner", "SeniorCitizen",
        "contract", "techSupport", "churn",
    )
    rows = ezr.csv(str(DATA))
    header = next(rows)
    positions = [header.index(field) for field in fields]
    for row in rows:
        customer = tuple(row[index] for index in positions)
        if "?" not in customer and customer[-1] in {"Yes", "No"}:
            yield customer


def tenure_band(months):
    if months <= 12:
        return "0–12 months"
    if months <= 36:
        return "13–36 months"
    return "37+ months"


def comparable_rates(customers, offer_field, current, alternative):
    """Weight both rates to the mix of current customers with a comparison."""
    groups = defaultdict(lambda: defaultdict(list))
    for months, internet, partner, senior, contract, support, churn in customers:
        offer = contract if offer_field == "contract" else support
        if offer in (current, alternative):
            width = 3 if months <= 12 else 6
            tenure_group = (width, max(0, months - 1) // width)
            groups[internet, tenure_group, partner, senior][offer].append(churn == "Yes")

    eligible = matched = comparison = 0
    current_churn = comparison_churn = 0.0
    for group in groups.values():
        before = group.get(current, [])
        after = group.get(alternative, [])
        eligible += len(before)
        if not before or not after:
            continue
        matched += len(before)
        comparison += len(after)
        current_churn += sum(before)
        comparison_churn += len(before) * sum(after) / len(after)
    if matched:
        return current_churn / matched, comparison_churn / matched, matched, comparison, eligible
    return None


def describe_change(before, after):
    difference = 100 * (before - after)
    direction = "lower" if difference >= 0 else "higher"
    return f"{before:.1%} vs. {after:.1%} churn ({abs(difference):.1f} percentage points {direction})"


def main():
    customers = list(load_customers())

    print("1. Free tech support for first-year month-to-month customers")
    first_year = [
        row for row in customers
        if row[0] <= 12 and row[1] in {"DSL", "Fiber_optic"} and row[4] == MONTHLY
    ]
    support = comparable_rates(first_year, "techSupport", "No", "Yes")
    if support:
        before, after, matched, comparison, eligible = support
        print(f"   Without vs. with tech support: {describe_change(before, after)}.")
        print(f"   The comparison covers {matched:,} of {eligible:,} eligible internet customers")
        print(f"   without support, compared with {comparison:,} customers who had support.")
    else:
        print("   There are too few comparable customers to estimate a difference.")

    print()
    print("2. Discount to switch month-to-month customers to a one-year contract")
    segments = defaultdict(list)
    for row in customers:
        segments[INTERNET_LABELS[row[1]], tenure_band(row[0])].append(row)

    ranked = []
    skipped = []
    for (internet, tenure), rows in segments.items():
        rates = comparable_rates(rows, "contract", MONTHLY, ANNUAL)
        if rates:
            before, after, matched, comparison, eligible = rates
            if min(matched, comparison) >= MIN_GROUP and matched / eligible >= MIN_COVERAGE:
                ranked.append((before - after, internet, tenure, rates))
                continue
        skipped.append(f"{internet}, {tenure}")

    print("   Month-to-month vs. one-year churn, ranked by estimated drop among switchers:")
    for _, internet, tenure, rates in sorted(ranked, reverse=True):
        before, after, matched, comparison, eligible = rates
        print(f"   {internet}, {tenure}: {describe_change(before, after)}.")
        print(f"     Compared {matched:,} of {eligible:,} monthly customers with {comparison:,} one-year customers.")
    if not ranked:
        print("   No segments met the comparison thresholds.")
    if skipped:
        print(f"   Too little comparison data to rank: {'; '.join(sorted(skipped))}.")
        print(f"   Ranking requires {MIN_GROUP} customers in each group and {MIN_COVERAGE:.0%} monthly coverage.")

    print()
    print("Both estimates compare customers with similar tenure, internet service,")
    print("partner status and senior-citizen status. Customers selected their existing")
    print("plans, so these historical gaps are planning estimates. A small randomized")
    print("pilot can measure the effect of giving support away or offering the discount,")
    print("including how many customers take the offer.")


if __name__ == "__main__":
    main()
