"""Estimate churn gaps for two retention offers from historical comparisons."""

from collections import defaultdict
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_PER_GROUP = 5
INTERNET = {"Fiber_optic": "Fiber optic", "DSL": "DSL", "No": "No internet"}
TENURE = ("First year (0–12 months)", "13–24 months", "25+ months")


def compare(rows, group, comparison_group, match_on):
    """Weight historical comparisons to the mix of eligible customers."""
    strata = defaultdict(lambda: (ezr.Sym(), ezr.Sym()))
    for row in rows:
        if row[group] in comparison_group:
            arm = comparison_group.index(row[group])
            ezr.add(strata[match_on(row)][arm], row["churn"])

    eligible = covered = peers = 0
    current = comparison = 0.0
    for baseline, alternative in strata.values():
        eligible += baseline.n
        if min(baseline.n, alternative.n) < MIN_PER_GROUP:
            continue
        covered += baseline.n
        peers += alternative.n
        current += baseline.has.get("Yes", 0)
        comparison += baseline.n * alternative.has.get("Yes", 0) / alternative.n

    if covered == 0:
        return eligible, None
    return eligible, (current / covered, comparison / covered, covered, peers)


def describe(eligible, estimate):
    if estimate is None:
        return f"Too few comparable records to estimate a gap ({eligible:,} eligible)."
    current, comparison, covered, peers = estimate
    gap = 100 * (current - comparison)
    direction = "lower" if gap >= 0 else "higher"
    return (
        f"{current:.1%} vs. {comparison:.1%} churn, "
        f"{abs(gap):.1f} percentage points {direction} in the comparison group "
        f"({covered:,} of {eligible:,} eligible customers compared with {peers:,} peers)."
    )


def tenure_segment(months):
    if months <= 12:
        return TENURE[0]
    if months <= 24:
        return TENURE[1]
    return TENURE[2]


def tenure_band(months):
    # Compare customers at similar points in their time with the company.
    return 0 if months == 0 else (months - 1) // 3 + 1


def main():
    source = ezr.csv(str(DATA))
    fields = ("tenure", "internetService", "techSupport", "contract", "churn")
    header = next(source)
    indexes = [header.index(field) for field in fields]
    rows = []
    for raw in source:
        row = dict(zip(fields, (raw[index] for index in indexes)))
        if (isinstance(row["tenure"], int) and row["internetService"] in INTERNET
                and row["churn"] in ("Yes", "No")):
            rows.append(row)

    first_year = [
        row for row in rows
        if row["contract"] == "Month_to_month" and row["tenure"] <= 12
        and row["internetService"] != "No"
    ]
    print("1. Free tech support for first-year month-to-month customers")
    print("   The offer applies to internet customers who do not already have tech support.")
    print("   Without vs. with tech support among customers with similar tenure and internet service.")
    print("  ", describe(*compare(
        first_year, "techSupport", ("No", "Yes"),
        lambda row: (row["internetService"], tenure_band(row["tenure"])),
    )))

    segments = defaultdict(list)
    for row in rows:
        if row["contract"] in ("Month_to_month", "One_year"):
            key = (INTERNET[row["internetService"]], tenure_segment(row["tenure"]))
            segments[key].append(row)

    print("\n2. Discount to move month-to-month customers to a one-year contract")
    print("   Segments ranked by the historical churn gap, largest reduction first.")
    print("   Month-to-month vs. one-year customers with similar tenure and the same internet service.")
    ranked = []
    for (service, tenure), members in segments.items():
        eligible, estimate = compare(
            members, "contract", ("Month_to_month", "One_year"),
            lambda row: tenure_band(row["tenure"]),
        )
        gap = estimate[0] - estimate[1] if estimate else float("-inf")
        ranked.append((gap, service, tenure, eligible, estimate))

    for _, service, tenure, eligible, estimate in sorted(
        ranked, key=lambda result: (-result[0], result[1], TENURE.index(result[2]))
    ):
        print(f"   {service} / {tenure} — {describe(eligible, estimate)}")

    print("\nHow to use these numbers")
    print("   Each comparison needs at least five customers on each side within a tenure band.")
    print("   Comparison rates are weighted to reflect the eligible customers we could compare.")
    print("   Customers chose their existing plans and services, so these historical gaps")
    print("   do not tell us how much either offer would actually reduce churn.")
    print("   For a limited-budget pilot, randomly offer each deal to some eligible customers")
    print("   and compare churn with those who received no offer over the same follow-up period.")
    print("   The contract ranking compares current contract holders. Discount uptake and cost")
    print("   would also determine which segment gives the best return.")


if __name__ == "__main__":
    main()
