"""Estimate churn changes by comparing customers within observed groups."""

from collections import defaultdict
from math import sqrt
from pathlib import Path
from typing import NamedTuple

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
TENURE_BANDS = (0, 3, 6, 12, 24, 48)
SEGMENT_LABELS = ("First year", "13–24 months", "25–48 months", "49+ months")
INTERNET_LABELS = {"DSL": "DSL", "Fiber_optic": "fiber", "No": "no internet"}


class Estimate(NamedTuple):
    target_count: int
    compared_count: int
    comparison_count: int
    current_rate: float
    comparison_rate: float
    margin: float

    @property
    def drop(self):
        return self.current_rate - self.comparison_rate


def estimate(strata, min_per_arm=5):
    """Weight each comparison rate by its share of eligible target customers."""
    target_count = compared_count = comparison_count = 0
    current_total = comparison_total = variance_total = 0.0

    for current, comparison in strata:
        n, m = len(current), len(comparison)
        target_count += n
        if min(n, m) < min_per_arm:
            continue
        compared_count += n
        comparison_count += m
        current_total += sum(current)
        comparison_total += n * sum(comparison) / m
        # Use a half-count for variance so unanimous groups still contribute.
        p, q = (sum(current) + 0.5) / (n + 1), (sum(comparison) + 0.5) / (m + 1)
        variance_total += n * n * (p * (1 - p) / n + q * (1 - q) / m)

    if compared_count:
        return Estimate(target_count, compared_count, comparison_count,
                        current_total / compared_count, comparison_total / compared_count,
                        1.96 * sqrt(variance_total) / compared_count)
    return Estimate(target_count, 0, 0, 0, 0, 0)


def describe(result):
    drop = 100 * result.drop
    return (
        f"{result.current_rate:.1%} to {result.comparison_rate:.1%}, "
        f"{abs(drop):.1f} percentage points {'lower' if drop >= 0 else 'higher'} "
        f"(approx. 95% range for the drop {drop - 100 * result.margin:+.1f} to "
        f"{drop + 100 * result.margin:+.1f} points).\n"
        f"    Compared {result.compared_count:,} of {result.target_count:,} eligible "
        f"customers with {result.comparison_count:,} comparison customers."
    )


def main():
    rows = ezr.csv(str(DATA))
    header = next(rows)
    fields = ("tenure", "internetService", "paymentMethod", "contract", "techSupport", "churn")
    columns = [header.index(field) for field in fields]
    support = defaultdict(lambda: ([], []))
    contracts = defaultdict(lambda: defaultdict(lambda: ([], [])))

    for row in rows:
        tenure, internet, payment, contract, tech, churn = (row[i] for i in columns)
        if (not isinstance(tenure, (int, float)) or internet not in INTERNET_LABELS
                or payment in ("?", "") or churn not in ("Yes", "No")):
            continue
        churned = churn == "Yes"
        tenure_band = sum(tenure > cutoff for cutoff in TENURE_BANDS)
        payment_group = payment == "Electronic_check"
        if (tenure <= 12 and contract == "Month_to_month" and internet != "No"
                and tech in ("No", "Yes")):
            support[internet, tenure_band, payment_group][tech == "Yes"].append(churned)
        if contract in ("Month_to_month", "One_year"):
            segment = sum(tenure > cutoff for cutoff in (12, 24, 48))
            contracts[segment, internet][tenure_band, payment_group][
                contract == "One_year"
            ].append(churned)

    print("1. Free tech support for first-year month-to-month customers")
    print("   Eligible customers have internet service and do not already have tech support.")
    result = estimate(support.values())
    if result.compared_count:
        print(f"   Estimated churn among customers who take the add-on: {describe(result)}")
    else:
        print("   Too few comparable customers to estimate a change.")

    print("\n2. Discount to switch month-to-month customers to one-year contracts")
    print("   Segments ranked by estimated churn reduction among customers who switch.")
    ranked = []
    suppressed = []
    for (segment, internet), strata in contracts.items():
        result = estimate(strata.values())
        label = f"{SEGMENT_LABELS[segment]}, {INTERNET_LABELS[internet]}"
        if result.compared_count >= 30 and result.comparison_count >= 30:
            ranked.append((label, result))
        elif result.target_count:
            suppressed.append(label)

    for label, result in sorted(ranked, key=lambda item: -item[1].drop):
        print(f"   {label}: {describe(result)}")
    if suppressed:
        print("   Too few comparable customers to rank " + "; ".join(sorted(suppressed)) + ".")

    print("\nHow to use these estimates")
    print("   Comparisons group customers by time with the company, internet type and")
    print("   whether they pay by electronic check. Each group needs at least five")
    print("   customers on each side. The ranges reflect approximate sampling uncertainty.")
    print("   Customers chose their existing plans and add-ons. Other differences may")
    print("   explain some of the gap, so test each offer on a small randomly selected")
    print("   group before committing budget. The dataset does not measure how many")
    print("   customers would accept either offer or how large a discount they need.")
    print("   For example, if half of eligible customers take tech support and only")
    print("   those who take it benefit, the estimated drop across the eligible group")
    print("   would be about half as large.")


if __name__ == "__main__":
    main()
