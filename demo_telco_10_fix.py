"""Compare observed churn for customers eligible for two retention offers."""

import csv
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
INTERNET = {"DSL": "DSL", "Fiber_optic": "Fiber optic", "No": "No internet"}
MIN_PER_GROUP = 20


def customers():
    with DATA.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            # Tenure is recorded as a number of months despite its lowercase header.
            if row["churn"] not in {"Yes", "No"} or row["tenure"] in {"?", ""}:
                continue
            yield row, int(row["tenure"]), row["churn"] == "Yes"


def compare(groups):
    """Weight both churn rates by the size of each eligible comparison group."""
    eligible = covered = observed_churn = 0
    comparison_churn = 0.0
    for untreated, treated in groups:
        eligible += len(untreated)
        if min(len(untreated), len(treated)) < MIN_PER_GROUP:
            continue
        covered += len(untreated)
        observed_churn += sum(untreated)
        comparison_churn += len(untreated) * sum(treated) / len(treated)
    if not covered:
        return eligible, covered, None, None
    return eligible, covered, observed_churn / covered, comparison_churn / covered


def main():
    support = defaultdict(lambda: ([], []))
    contracts = defaultdict(lambda: defaultdict(lambda: ([], [])))
    for row, months, churned in customers():
        internet = row["internetService"]
        contract = row["contract"]
        add_on = row["techSupport"]

        if (1 <= months <= 12 and contract == "Month_to_month"
                and internet in {"DSL", "Fiber_optic"} and add_on in {"No", "Yes"}):
            support[internet, (months - 1) // 3][add_on == "Yes"].append(churned)

        if internet in INTERNET and contract in {"Month_to_month", "One_year"}:
            year = (max(1, months) - 1) // 12
            quarter = (max(1, months) - 1) // 3
            contracts[internet, year][quarter][contract == "One_year"].append(churned)

    print("1. Free tech support for first-year month-to-month customers")
    eligible, covered, observed, comparison = compare(support.values())
    print("   Eligible customers have DSL or fiber, 1–12 months of tenure, "
          "and no tech support.")
    if covered:
        print(f"   Observed churn was {observed:.1%} without support and "
              f"{comparison:.1%} among comparable customers with support.")
        drop = (observed - comparison) * 100
        direction = "lower" if drop >= 0 else "higher"
        print(f"   Churn was {abs(drop):.1f} percentage points {direction} "
              f"in this comparison (covers {covered:,} of {eligible:,} "
              "eligible customers).")
    else:
        print("   There were too few comparable customers to estimate a difference.")

    print("\n2. Discount to switch month-to-month customers to a one-year contract")
    ranked = []
    skipped = []
    for (internet, year), groups in contracts.items():
        eligible, covered, observed, comparison = compare(groups.values())
        if not eligible:
            continue
        first = 0 if year == 0 else year * 12 + 1
        label = f"{INTERNET[internet]}, {first}–{(year + 1) * 12} months"
        if covered:
            ranked.append((observed - comparison, label, eligible, covered,
                           observed, comparison))
        else:
            skipped.append(label)

    if ranked:
        print("   Ranked by the largest observed drop, in percentage points (pp).")
        print("   Segment                       Monthly vs annual     Drop     Coverage")
    for drop, label, eligible, covered, observed, comparison in sorted(ranked, reverse=True):
        print(f"   {label:<29} {observed:5.1%} vs {comparison:5.1%}  "
              f"{drop * 100:+5.1f} pp  ({covered:,} of {eligible:,} customers covered)")
    if skipped:
        print("   Too few comparable customers to rank: " + "; ".join(sorted(skipped)) + ".")

    print("\nBoth comparisons use customers with the same internet type and similar "
          "tenure (three-month bands). Each band needs at least "
          f"{MIN_PER_GROUP} customers in each group. The rates reflect the mix "
          "of month-to-month customers eligible for each offer.")
    print("These are historical differences. Customers who chose support or an annual "
          "contract may differ in other ways, and discount uptake is unknown. "
          "Use the rankings to choose where to test the offers. A randomized "
          "pilot can measure how much churn the offers actually prevent.")


if __name__ == "__main__":
    main()
