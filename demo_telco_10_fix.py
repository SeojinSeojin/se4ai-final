"""Estimate churn differences for two retention offers from historical records."""

from collections import defaultdict

from demo_telco_01_remember import DATA, read_customers, tenure_band
from demo_telco_05_blame import CHURN, PAYMENT
from demo_telco_06_blame import BILL
from demo_telco_07_blame import compare

MONTHLY = "Month_to_month"
ANNUAL = "One_year"
INTERNET = "internetService"
SUPPORT = "techSupport"
SERVICE_LABELS = {"No": "No internet", "DSL": "DSL", "Fiber_optic": "Fiber"}


def matched_churn(rows, offer, new_value, controls):
    """Compare churn using the mix of customers eligible for the offer."""
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[name] for name in controls)].append(row)

    eligible = matched = comparison = 0
    before = after = 0.0
    for key, group in groups.items():
        target = sum(row[offer] != new_value for row in group)
        eligible += target
        count, rates = compare({key: group}, lambda members: (
            row[offer] == new_value for row in members
        ))
        if count:
            matched += target
            comparison += count - target
            before += target * rates[0]
            after += target * rates[1]
    if not matched:
        return eligible, 0, 0, 0.0, 0.0
    return eligible, matched, comparison, before / matched, after / matched


def show_support(rows):
    print("1. Free tech support for first-year month-to-month customers")
    first_year = [row for row in rows if row["contract"] == MONTHLY
                  and 0 <= int(row["tenure"]) <= 12
                  and row[INTERNET] in ("DSL", "Fiber_optic")
                  and row[SUPPORT] in ("Yes", "No")]
    eligible, matched, comparison, before, after = matched_churn(
        first_year, SUPPORT, "Yes", ("tenure", INTERNET, PAYMENT)
    )
    if not matched:
        print("  Too few comparable customers to estimate a churn change.")
        return
    difference = 100 * (before - after)
    direction = "lower" if difference >= 0 else "higher"
    print(f"  Historical churn was {before:.1%} without support and {after:.1%} with it, "
          f"or {abs(difference):.1f} percentage points {direction} with support.")
    print(f"  We found {comparison:,} customers with support to compare with {matched:,} "
          f"of the {eligible:,} first-year monthly internet customers without it. "
          "The comparison accounts for months with us, internet type and payment method.")


def show_contracts(rows):
    print("\n2. Which monthly customers could benefit most from a one-year contract?")
    segments = defaultdict(list)
    for row in rows:
        if row["contract"] in (MONTHLY, ANNUAL):
            segments[tenure_band(row["tenure"]), row[INTERNET]].append(row)

    ranked = []
    for (tenure, service), segment in segments.items():
        eligible, matched, comparison, before, after = matched_churn(
            segment, "contract", ANNUAL, (PAYMENT, SUPPORT)
        )
        if min(matched, comparison) >= 30 and before > after:
            ranked.append((before - after, tenure, SERVICE_LABELS[service],
                           eligible, matched, before, after))

    print("  We compared customers in the same time-with-us band and internet type, "
          "accounting for payment method and tech support. Each ranked segment had "
          "at least 30 comparable customers on each contract type.")
    if not ranked:
        print("  No segment with enough comparable customers showed lower churn.")
    for drop, tenure, service, eligible, matched, before, after in sorted(
        ranked, reverse=True
    )[:3]:
        print(f"  {service}, {tenure}: {100 * drop:.1f} percentage points lower "
              f"({before:.1%} monthly vs. {after:.1%} on one-year contracts; "
              f"{matched:,} of {eligible:,} monthly customers matched).")


def main():
    rows = [row for _, row in read_customers(DATA)
            if row[CHURN] in ("Yes", "No") and row[INTERNET] in SERVICE_LABELS
            and all(row[name] is not None for name in
                    ("contract", "tenure", PAYMENT, SUPPORT, BILL))]
    show_support(rows)
    show_contracts(rows)
    print("\nThese are historical comparisons. The actual churn reduction and "
          "how many customers would accept either offer are unknown. "
          "A small randomized pilot could measure both before you commit the budget.")


if __name__ == "__main__":
    main()
