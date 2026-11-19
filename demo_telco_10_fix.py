"""Compare historical churn for two retention offers."""

from collections import Counter, defaultdict

import ezr
from demo_telco_01_remember import tenure_band
from demo_telco_03_remember import DATA


MONTHLY, ANNUAL = "Month_to_month", "One_year"
FIRST_YEAR = tenure_band(12)
MIN_PER_CONTRACT = 30
INTERNET = {"DSL": "DSL", "Fiber_optic": "Fiber", "No": "No internet"}


def rate(counts):
    return counts["Yes"] / counts.total()


def comparison(baseline, alternative):
    gap = 100 * (baseline - alternative)
    direction = "lower" if gap >= 0 else "higher"
    return f"{baseline:.1%} vs. {alternative:.1%} ({abs(gap):.1f} percentage points {direction})"


def main():
    source = ezr.csv(DATA)
    names = next(source)
    tenure, internet, contract, support, churn = (
        names.index(name) for name in ("tenure", "internetService", "contract", "techSupport", "churn")
    )
    support_groups = defaultdict(lambda: defaultdict(Counter))
    contracts = defaultdict(lambda: defaultdict(Counter))

    for row in source:
        months, service, term, addon, status = (
            row[i] for i in (tenure, internet, contract, support, churn)
        )
        if status not in ("Yes", "No") or months == "?" or service not in INTERNET:
            continue
        band = tenure_band(months)
        if term in (MONTHLY, ANNUAL):
            contracts[service, band][term][status] += 1
        if term == MONTHLY and band == FIRST_YEAR and service != "No" and addon in ("No", "Yes"):
            support_groups[service, max(0, months - 1) // 3][addon][status] += 1

    print("How much might free tech support reduce first-year churn?")
    eligible = sum(group["No"].total() for group in support_groups.values())
    matched = [group for group in support_groups.values() if group["No"] and group["Yes"]]
    covered = sum(group["No"].total() for group in matched)
    if covered:
        baseline = sum(group["No"]["Yes"] for group in matched) / covered
        alternative = sum(group["No"].total() * rate(group["Yes"]) for group in matched) / covered
        print(f"  Historical churn was {comparison(baseline, alternative)} with tech support.")
        print(f"  The comparison covers {covered:,} of {eligible:,} first-year month-to-month "
              "internet customers without support. It compares customers with the same internet "
              "service and similar tenure, weighted to the customers without support.")
    else:
        print("  There are too few comparable records to estimate a historical gap.")
    print("  The data show who already had support. The effect of offering it for free is unknown.")

    print("\nWhich segments are the strongest candidates for a one-year contract discount?")
    print(f"  Ranked by historical churn gap among groups with at least {MIN_PER_CONTRACT} "
          "customers on each contract type.")
    ranked = []
    for (service, band), group in contracts.items():
        monthly, annual = group[MONTHLY], group[ANNUAL]
        sizes = monthly.total(), annual.total()
        if min(sizes) >= MIN_PER_CONTRACT:
            baseline, alternative = rate(monthly), rate(annual)
            ranked.append((baseline - alternative, service, band, baseline, alternative, sizes))
    for _, service, band, baseline, alternative, (monthly_n, annual_n) in sorted(ranked, reverse=True):
        print(f"  {INTERNET[service]}, {band.lower()} — {comparison(baseline, alternative)} "
              f"on one-year contracts ({monthly_n:,} monthly, {annual_n:,} one-year).")
    if not ranked:
        print("  No segments met the minimum sample size.")
    print("  These gaps can help prioritize a small pilot. The data leave open who would "
          "accept the discount and how many departures the offer would prevent.")


if __name__ == "__main__":
    main()
