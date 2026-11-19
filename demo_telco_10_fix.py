"""Estimate churn differences from comparable groups in the Telco snapshot."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_GROUP = 10
INTERNET = {"DSL": "DSL", "Fiber_optic": "Fiber internet", "No": "No internet"}
TENURE = ("0–3 months", "4–12 months", "13–24 months", "25+ months")


@dataclass
class Comparison:
    eligible: int = 0
    covered: int = 0
    baseline_events: float = 0
    alternative_events: float = 0

    @property
    def drop(self):
        return (self.baseline_events - self.alternative_events) / self.covered

    def include(self, baseline, alternative):
        self.eligible += len(baseline)
        if min(len(baseline), len(alternative)) < MIN_GROUP:
            return
        self.covered += len(baseline)
        self.baseline_events += sum(baseline)
        self.alternative_events += len(baseline) * sum(alternative) / len(alternative)

    def describe(self):
        if not self.covered:
            return f"too few comparable records ({self.eligible:,} eligible)"
        baseline = self.baseline_events / self.covered
        alternative = self.alternative_events / self.covered
        direction = "lower" if self.drop >= 0 else "higher"
        return (
            f"{baseline:.1%} vs {alternative:.1%} churn, "
            f"{abs(self.drop) * 100:.1f} percentage points {direction} "
            f"({self.covered:,} of {self.eligible:,} eligible customers represented)"
        )


def tenure_band(months):
    for band, limit in zip(TENURE, (3, 12, 24)):
        if months <= limit:
            return band
    return TENURE[-1]


def main():
    rows = ezr.csv(str(DATA))
    names = next(rows)
    fields = ("tenure", "internetService", "paymentMethod", "contract", "techSupport", "churn")
    columns = [names.index(field) for field in fields]
    support = defaultdict(lambda: ([], []))
    contracts = defaultdict(lambda: ([], []))
    missing_support = missing_contract = 0
    for row in rows:
        months, internet, payment, contract, tech, churn = (row[i] for i in columns)
        # This file spells tenure with a lowercase initial. The business
        # question explicitly uses its recorded values as months.
        first_year = isinstance(months, (int, float)) and 0 <= months <= 12
        usable = (
            isinstance(months, (int, float)) and months >= 0
            and internet in INTERNET and payment not in ("?", "")
            and churn in ("Yes", "No")
        )
        if not usable:
            missing_contract += contract == "Month_to_month"
            missing_support += contract == "Month_to_month" and first_year and tech == "No"
            continue

        band = tenure_band(months)
        electronic_check = payment == "Electronic_check"
        churned = churn == "Yes"

        if first_year and contract == "Month_to_month" and internet != "No":
            if tech in ("No", "Yes"):
                support[internet, band, electronic_check][tech == "Yes"].append(churned)

        if contract in ("Month_to_month", "One_year"):
            contracts[internet, band, electronic_check][contract == "One_year"].append(churned)

    support_result = Comparison(eligible=missing_support)
    for baseline, alternative in support.values():
        support_result.include(baseline, alternative)

    segments = defaultdict(Comparison)
    for (internet, band, _), (baseline, alternative) in contracts.items():
        if baseline:
            segments[internet, band].include(baseline, alternative)

    print("1. Free tech support for first-year month-to-month customers")
    print(f"   Without vs with support: {support_result.describe()}.")
    print("   Eligible customers have internet service and do not already have tech support.")
    print()
    print("2. Discount to move month-to-month customers onto a one-year contract")
    print("   Ranked by the largest observed churn drop. Rates are month-to-month vs one-year.")
    ranked = sorted(
        ((key, result) for key, result in segments.items() if result.covered),
        key=lambda item: (-item[1].drop, item[0]),
    )
    for (internet, band), result in ranked:
        print(f"   {INTERNET[internet]}, {band}: {result.describe()}.")
    for (internet, band), result in sorted(segments.items()):
        if not result.covered:
            print(f"   {INTERNET[internet]}, {band}: {result.describe()}.")
    if missing_contract:
        print(f"   {missing_contract:,} month-to-month records lack data for the comparison.")
    print()
    print("Each comparison uses the same internet type, tenure band, and electronic-check")
    print("status, with at least 10 customers on each side. The alternative rates are")
    print("weighted to reflect the eligible month-to-month customers with comparisons.")
    print("These are historical differences. Customers on different plans may differ")
    print("in other ways, so the effect of either offer is unknown. The data cannot tell")
    print("us how many would accept the discount or whether it would pay for itself.")
    print("For a limited-budget discount pilot, fiber customers with 25+ months have")
    print("a large observed gap and broader coverage than the top-ranked segment.")
    print("Randomly offer the discount to some eligible customers and compare churn")
    print("with those who continue on their current plan.")


if __name__ == "__main__":
    main()
