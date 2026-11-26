"""Estimate churn differences using comparable groups in the telco CSV."""

import csv
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_GROUP = 10
MIN_COVERAGE = 0.60
MONTHLY = "Month_to_month"
ONE_YEAR = "One_year"
INTERNET_NAMES = {"DSL": "DSL", "Fiber_optic": "Fiber optic", "No": "No internet"}
TENURE_NAMES = ("First year", "Second year", "Years 3–4", "Year 5 onward")


def load_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            # Only the fields used in the comparisons need to be present.
            fields = ("tenure", "contract", "internetService", "paymentMethod",
                      "techSupport", "churn")
            if any(row[field].strip() in {"", "?"} for field in fields):
                continue
            row["tenure"] = int(row["tenure"])
            row["churn"] = int(row["churn"] == "Yes")
            yield row


def compare(customers, offer_field, current, alternative, match_key):
    """Weight both churn rates to the current customers in comparable groups."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in customers:
        groups[match_key(row)][row[offer_field]].append(row["churn"])

    total = matched = churned = 0
    expected = 0.0
    for group in groups.values():
        baseline, comparison = group[current], group[alternative]
        total += len(baseline)
        if min(len(baseline), len(comparison)) < MIN_GROUP:
            continue
        matched += len(baseline)
        churned += sum(baseline)
        expected += len(baseline) * sum(comparison) / len(comparison)

    if not matched:
        return total, matched, None, None
    return total, matched, churned / matched, expected / matched


def payment_group(row):
    return row["paymentMethod"] == "Electronic_check"


def tech_support_key(row):
    tenure = row["tenure"]
    band = 0 if tenure <= 3 else 1 if tenure <= 6 else 2
    return row["internetService"], band, payment_group(row)


def tenure_segment(tenure):
    if tenure <= 12:
        return 0
    if tenure <= 24:
        return 1
    if tenure <= 48:
        return 2
    return 3


def contract_key(row):
    return (max(row["tenure"] - 1, 0) // 6, payment_group(row))


def difference(before, after):
    points = (before - after) * 100
    if abs(points) < 0.05:
        return "about the same"
    direction = "lower" if points > 0 else "higher"
    return f"{abs(points):.1f} percentage points {direction}"


def main():
    customers = list(load_customers())
    print("1. Free tech support for first-year month-to-month customers")
    eligible = [
        row for row in customers
        if row["contract"] == MONTHLY and row["tenure"] <= 12
        and row["internetService"] in {"DSL", "Fiber_optic"}
    ]
    total, matched, before, after = compare(
        eligible, "techSupport", "No", "Yes", tech_support_key
    )
    if matched and matched / total >= MIN_COVERAGE:
        print(f"   Churn was {before:.1%} among customers without support versus "
              f"{after:.1%} among comparable customers with support.")
        print(f"   That is {difference(before, after)} among customers with support.")
    else:
        print("   Too few comparable customers to estimate the churn difference.")
    print(f"   The comparison covers {matched:,} of {total:,} eligible customers "
          "who lacked support.")

    print("\n2. Discount to move month-to-month customers to one-year contracts")
    segments = defaultdict(list)
    for row in customers:
        if row["contract"] in {MONTHLY, ONE_YEAR}:
            segments[row["internetService"], tenure_segment(row["tenure"])].append(row)

    ranked, sparse = [], []
    for (service, tenure), rows in segments.items():
        label = f"{INTERNET_NAMES[service]}, {TENURE_NAMES[tenure].lower()}"
        total, matched, before, after = compare(
            rows, "contract", MONTHLY, ONE_YEAR, contract_key
        )
        if matched and matched / total >= MIN_COVERAGE:
            ranked.append((before - after, label, before, after, matched, total))
        elif total:
            sparse.append((label, matched, total))

    if ranked:
        print("   Ranked by the observed churn difference, biggest drop first.")
        print("   Customer counts show how many monthly customers had a comparison.")
        for _, label, before, after, matched, total in sorted(ranked, reverse=True):
            print(f"   {label}: {before:.1%} monthly vs {after:.1%} one-year "
                  f"({difference(before, after)}, {matched:,}/{total:,} customers)")
    else:
        print("   Too few comparable customers to rank the segments.")
    if sparse:
        print("   Too few comparable customers to rank these segments:")
        for label, matched, total in sorted(sparse):
            print(f"   {label} ({matched:,}/{total:,} customers)")

    print("\nHow to read these numbers")
    print("   Comparisons group customers by internet service, time as a customer, "
          "and whether they pay by electronic check.")
    print(f"   Each comparison needs at least {MIN_GROUP} customers on each side "
          f"and must cover at least {MIN_COVERAGE:.0%} of the target group.")
    print("   These are historical differences. A free offer or discount could "
          "produce a different result, and the data cannot tell us how many "
          "customers would accept a discount.")


if __name__ == "__main__":
    main()
