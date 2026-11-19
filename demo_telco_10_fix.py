"""Compare observed churn for customers eligible for two retention offers."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_GROUP = 30
INTERNET = {"DSL": "DSL", "Fiber_optic": "fiber optic", "No": "no internet service"}
TENURE_BANDS = ((0, 12), (13, 24), (25, 48), (49, 72))


@dataclass
class Comparison:
    baseline: float
    comparison: float
    baseline_n: int
    comparison_n: int
    eligible_n: int

    @property
    def drop(self):
        return 100 * (self.baseline - self.comparison)


def compare(rows, exposure, baseline, comparison, match_fields):
    """Weight shared strata by their share of the eligible baseline group."""
    strata = defaultdict(lambda: defaultdict(lambda: ezr.Num("Churn")))
    eligible_n = 0
    for row in rows:
        group = row[exposure]
        if group not in (baseline, comparison) or row["churn"] not in ("Yes", "No"):
            continue
        eligible_n += group == baseline
        key = tuple(row[field] for field in match_fields)
        if "?" not in key:
            ezr.add(strata[key][group], int(row["churn"] == "Yes"))

    shared = [
        (groups[baseline], groups[comparison])
        for groups in strata.values()
        if baseline in groups and comparison in groups
    ]
    baseline_n = sum(left.n for left, _ in shared)
    comparison_n = sum(right.n for _, right in shared)
    if min(baseline_n, comparison_n) < MIN_GROUP:
        return None
    return Comparison(
        sum(left.n * ezr.mid(left) for left, _ in shared) / baseline_n,
        sum(left.n * ezr.mid(right) for left, right in shared) / baseline_n,
        baseline_n,
        comparison_n,
        eligible_n,
    )


def describe(result):
    direction = "lower" if result.drop >= 0 else "higher"
    return (
        f"{result.baseline:.1%} vs {result.comparison:.1%} churn "
        f"({abs(result.drop):.1f} percentage points {direction})"
        f" — {result.baseline_n:,}/{result.eligible_n:,} eligible customers covered, "
        f"{result.comparison_n:,} comparison customers"
    )


def main():
    records = ezr.csv(str(DATA))
    header = next(records)
    rows = []
    for values in records:
        row = dict(zip(header, values))
        # The source labels tenure as symbolic, but the values count months.
        if isinstance(row["tenure"], int) and row["internetService"] in INTERNET:
            rows.append(row)

    print("1. Free tech support for first-year month-to-month customers")
    first_year = [
        row for row in rows
        if row["contract"] == "Month_to_month" and 0 <= row["tenure"] <= 12
        and row["internetService"] != "No"
    ]
    support = compare(first_year, "techSupport", "No", "Yes", ("tenure", "internetService"))
    if support:
        print(f"Without vs with tech support: {describe(support)}.")
        print(f"That is about {abs(support.drop):.0f} "
              f"{'fewer' if support.drop >= 0 else 'more'} churned accounts per 100 "
              "in the historical comparison.")
    else:
        print("Too few comparable customers to estimate a churn gap.")
    print("This comparison covers internet customers and accounts for tenure and internet type.")

    print("\n2. Discount to switch from month-to-month to a one-year contract")
    results = []
    skipped = 0
    for start, end in TENURE_BANDS:
        for internet, label in INTERNET.items():
            segment = [
                row for row in rows
                if start <= row["tenure"] <= end and row["internetService"] == internet
            ]
            result = compare(segment, "contract", "Month_to_month", "One_year", ("tenure",))
            if result:
                results.append((result, f"{start}–{end} months, {label}"))
            else:
                skipped += 1

    print("Month-to-month vs one-year churn, ranked by the size of the observed drop.")
    for result, label in sorted(results, key=lambda item: item[0].drop, reverse=True):
        print(f"  {label}: {describe(result)}.")
    if skipped:
        print(f"Excluded {skipped} segments with fewer than {MIN_GROUP} comparable "
              "customers in either contract group.")

    print("\nBoth comparisons use customers with the same number of months of tenure. "
          "Coverage counts eligible customers for whom a comparison was available. "
          "Customers chose their plans and services, so these gaps can reflect other differences. "
          "The data cannot tell us how many customers would accept either offer or how much "
          "churn the offers would prevent. For a limited-budget pilot, start with the largest "
          "well-covered gaps and randomly offer the incentive to some eligible customers.")


if __name__ == "__main__":
    main()
