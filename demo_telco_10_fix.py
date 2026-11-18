"""Estimate churn differences by standardizing historical comparisons."""
from collections import defaultdict
from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "Month_to_month"
ONE_YEAR = "One_year"
MIN_CELL = 10
MIN_SEGMENT = 50
MIN_COVERAGE = 0.70


@dataclass
class Comparison:
    baseline: float
    alternative: float
    margin: float
    matched: int
    eligible: int

    @property
    def drop(self):
        return self.baseline - self.alternative

    @property
    def coverage(self):
        return self.matched / self.eligible if self.eligible else 0


def compare(rows, strata, baseline, alternative):
    """Weight both observed rates by the eligible customers in each usable cell."""
    cells = defaultdict(lambda: [[], []])
    for row in rows:
        key = strata(row)
        if baseline(row):
            cells[key][0].append(int(row["churn"] == "Yes"))
        if alternative(row):
            cells[key][1].append(int(row["churn"] == "Yes"))

    eligible = sum(len(current) for current, _ in cells.values())
    matched = 0
    current_total = other_total = variance = 0.0
    for current, other in cells.values():
        n, m = len(current), len(other)
        if min(n, m) < MIN_CELL:
            continue
        p, q = sum(current) / n, sum(other) / m
        matched += n
        current_total += n * p
        other_total += n * q
        # Add half a success and failure for the variance calculation so an
        # all-churn or no-churn cell still contributes sampling uncertainty.
        p_smooth = (sum(current) + 0.5) / (n + 1)
        q_smooth = (sum(other) + 0.5) / (m + 1)
        variance += n**2 * (
            p_smooth * (1 - p_smooth) / n + q_smooth * (1 - q_smooth) / m
        )
    if not matched:
        return Comparison(0, 0, 0, 0, eligible)
    return Comparison(
        current_total / matched, other_total / matched,
        1.96 * sqrt(variance) / matched, matched, eligible,
    )


def tenure_band(months):
    for limit in (3, 6, 12, 18, 24, 36, 48, 60):
        if months <= limit:
            return limit
    return 72


def electronic_check(row):
    return row["paymentMethod"] == "Electronic_check"


def summary(result):
    return (
        f"{result.baseline:.1%} to {result.alternative:.1%} churn "
        f"({100 * result.drop:+.1f} percentage-point reduction, "
        f"approx. 95% sampling range {100 * (result.drop - result.margin):+.1f} "
        f"to {100 * (result.drop + result.margin):+.1f} points). "
        f"Comparable groups cover {result.matched:,} of {result.eligible:,} "
        f"eligible accounts ({result.coverage:.0%})."
    )


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    fields = ("tenure", "internetService", "contract", "techSupport", "paymentMethod", "churn")
    rows = [dict(zip(table.names, row)) for row in table.rows]
    rows = [row for row in rows if all(row[field] != "?" for field in fields)
            and row["churn"] in ("Yes", "No")]

    print("1. Free tech support for month-to-month customers in their first year")
    first_year = [
        row for row in rows
        if row["contract"] == MONTHLY and row["tenure"] <= 12
        and row["techSupport"] in ("Yes", "No")
    ]
    support = compare(
        first_year,
        lambda row: (row["internetService"], tenure_band(row["tenure"]), electronic_check(row)),
        lambda row: row["techSupport"] == "No",
        lambda row: row["techSupport"] == "Yes",
    )
    if support.matched:
        print("   " + summary(support))
    else:
        print("   Too few comparable accounts to estimate a difference.")
    print("   This compares internet customers with and without support at similar")
    print("   tenure and internet service, grouped by whether they pay by electronic check.")
    print("   The offer would target customers who can use the add-on and lack support.")

    print("\n2. Discount to switch from month-to-month to a one-year contract")
    segments = defaultdict(list)
    for row in rows:
        months = row["tenure"]
        tenure = "0–12 months" if months <= 12 else "13–24 months" if months <= 24 else "25+ months"
        segments[tenure, row["internetService"]].append(row)

    ranked = []
    omitted = []
    for (tenure, internet), members in segments.items():
        service = {"Fiber_optic": "Fiber optic", "No": "No internet"}.get(internet, internet)
        label = f"{service}, {tenure}"
        result = compare(
            members,
            lambda row: (
                tenure_band(row["tenure"]), electronic_check(row), row["techSupport"],
            ),
            lambda row: row["contract"] == MONTHLY,
            lambda row: row["contract"] == ONE_YEAR,
        )
        if result.matched >= MIN_SEGMENT and result.coverage >= MIN_COVERAGE:
            ranked.append((label, result))
        elif result.eligible:
            omitted.append(f"{label} ({result.matched:,}/{result.eligible:,} comparable)")
    ranked.sort(key=lambda item: item[1].drop, reverse=True)

    for rank, (label, result) in enumerate(ranked, 1):
        print(f"   {rank}. {label}: {summary(result)}")
    if not ranked:
        print("   Too few comparable accounts to rank the segments.")
    if omitted:
        print("   Too little comparable data to rank: " + "; ".join(sorted(omitted)) + ".")
    print("   Within each segment, the comparison groups accounts by tenure, electronic")
    print("   check use and existing tech support. The ranking uses the estimated churn")
    print("   difference in percentage points. A segment needs at least 50 comparable")
    print("   monthly accounts and 70% coverage to be ranked.")

    print("\nThese are historical comparisons. Customers chose their plans and add-ons,")
    print("so the differences can also reflect who chose them. The data do not show")
    print("how many customers would accept either offer or what the discount would cost.")
    print("For a limited budget, try the offers with randomly selected eligible accounts")
    print("and compare churn with a similar group that receives the usual service.")


if __name__ == "__main__":
    main()
