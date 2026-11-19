"""Estimate historical churn differences for two retention offers."""

from collections import defaultdict
from pathlib import Path

import ezr


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_PER_ARM = 5
MIN_SEGMENT_ARM = 20
MIN_COVERAGE = 0.50
TENURE = ("First year (0–12 months)", "13–24 months", "25–48 months", "49+ months")
INTERNET = {"DSL": "DSL", "Fiber_optic": "fiber", "No": "no internet"}


def load_customers():
    rows = ezr.csv(str(DATA))
    header = next(rows)
    fields = ("tenure", "internetService", "SeniorCitizen", "phoneService",
              "techSupport", "contract", "churn")
    positions = [header.index(field) for field in fields]
    for row in rows:
        values = [row[pos] for pos in positions]
        tenure, internet, senior, phone, support, contract, churn = values
        if (not isinstance(tenure, (int, float)) or internet not in INTERNET
                or senior not in (0, 1) or phone not in ("Yes", "No")
                or churn not in ("Yes", "No")):
            continue
        yield tenure, internet, senior, phone, support, contract, churn == "Yes"


def tenure_band(months):
    return sum(months > boundary for boundary in (12, 24, 48))


def new_strata():
    return defaultdict(lambda: (ezr.Num(), ezr.Num()))


def compare(strata):
    """Standardize comparison churn to the target customers in shared strata."""
    total = sum(target.n for target, _ in strata.values())
    shared = [(target, comparison) for target, comparison in strata.values()
              if min(target.n, comparison.n) >= MIN_PER_ARM]
    covered = sum(target.n for target, _ in shared)
    if not covered:
        return None
    baseline = sum(target.n * target.mu for target, _ in shared) / covered
    comparison_rate = sum(target.n * comparison.mu
                          for target, comparison in shared) / covered
    comparison_count = sum(comparison.n for _, comparison in shared)
    return baseline, comparison_rate, covered, total, comparison_count


def describe(result):
    baseline, comparison, covered, total, comparison_count = result
    difference = 100 * (baseline - comparison)
    return (f"{baseline:.1%} versus {comparison:.1%} churn "
            f"({abs(difference):.1f} percentage points "
            f"{'lower' if difference >= 0 else 'higher'}), "
            f"{covered:,}/{total:,} target customers covered ({covered / total:.0%}), "
            f"{comparison_count:,} comparison customers")


def main():
    support_strata = new_strata()
    contract_segments = defaultdict(new_strata)
    for tenure, internet, senior, phone, support, contract, churn in load_customers():
        if tenure <= 12 and contract == "Month_to_month" and internet != "No":
            if support in ("No", "Yes"):
                # Use finer tenure bands within the first year.
                key = (sum(tenure > boundary for boundary in (3, 6, 9)),
                       internet, senior, phone)
                ezr.add(support_strata[key][support == "Yes"], churn)

        if contract in ("Month_to_month", "One_year"):
            segment = (tenure_band(tenure), internet)
            ezr.add(contract_segments[segment][senior, phone][contract == "One_year"],
                    churn)

    print("1. Free tech support for first-year month-to-month customers")
    support_result = compare(support_strata)
    if support_result:
        print("   Comparing internet customers without support to similar customers with it,")
        print(f"   {describe(support_result)}.")
    else:
        print("   Too few comparable customers to estimate a churn difference.")
    print("   This offer assumes an internet subscription and targets customers who lack support.")

    print("\n2. Discount to switch from month-to-month to a one-year contract")
    ranked = []
    excluded = []
    for segment, strata in contract_segments.items():
        result = compare(strata)
        if (result is None or min(result[2], result[4]) < MIN_SEGMENT_ARM
                or result[2] / result[3] < MIN_COVERAGE):
            excluded.append(segment)
            continue
        ranked.append((result[0] - result[1], segment, result))

    print("   Month-to-month versus one-year churn, ranked by the historical gap.")
    for _, (band, internet), result in sorted(ranked, reverse=True):
        print(f"   {TENURE[band]}, {INTERNET[internet]}: {describe(result)}.")
    if not ranked:
        print("   Too few comparable customers to rank the segments.")
    if excluded:
        print("   Too few comparable customers to rank these segments:")
        for band, internet in sorted(excluded):
            print(f"   {TENURE[band]}, {INTERNET[internet]}.")

    print("\nHow to read these estimates")
    print("   Each comparison uses customers with similar tenure and the same internet")
    print("   type, senior status and phone service. Rates use the mix of target customers")
    print("   in groups with at least five customers on each side. Ranked segments also")
    print("   require at least 20 customers on each side and 50% target coverage.")
    print("   Customers chose their existing plans and add-ons. These gaps may reflect")
    print("   other differences, and the data cannot tell us how many would accept a")
    print("   discount or how much either offer would actually reduce churn. A small")
    print("   randomized offer test can measure that before a wider rollout.")


if __name__ == "__main__":
    main()
