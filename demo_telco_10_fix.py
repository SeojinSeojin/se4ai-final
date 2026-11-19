"""Compare historical churn rates for the two proposed retention offers."""

import csv
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "Month_to_month"
MIN_PER_GROUP = 10
INTERNET_LABELS = {"Fiber_optic": "Fiber optic", "DSL": "DSL", "No": "No internet"}


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            # The CSV spells tenure with a lowercase letter. Convert it only
            # for the month ranges needed in this analysis.
            tenure = row["tenure"].strip()
            if tenure in {"", "?"} or row["churn"] not in {"Yes", "No"}:
                continue
            yield {
                "months": int(tenure),
                "internet": row["internetService"],
                "dependents": row["dependents"],
                "contract": row["contract"],
                "support": row["techSupport"],
                "churned": row["churn"] == "Yes",
            }


def tenure_band(months, cutoffs):
    return next((cutoff for cutoff in cutoffs if months <= cutoff), float("inf"))


def compare(customers, field, current, alternative):
    """Weight both rates by the current group's mix in comparable strata."""
    strata = defaultdict(lambda: defaultdict(list))
    for customer in customers:
        if customer[field] not in {current, alternative}:
            continue
        key = (
            customer["internet"],
            tenure_band(customer["months"], (3, 6, 12, 24, 36, 48, 60)),
            customer["dependents"],
        )
        strata[key][customer[field]].append(customer["churned"])

    eligible = matched = comparison_count = current_churn = 0
    expected_churn = 0.0
    for (internet, _, dependents), groups in strata.items():
        before, after = groups[current], groups[alternative]
        eligible += len(before)
        if internet not in INTERNET_LABELS or dependents not in {"Yes", "No"}:
            continue
        if min(len(before), len(after)) < MIN_PER_GROUP:
            continue
        matched += len(before)
        comparison_count += len(after)
        current_churn += sum(before)
        expected_churn += len(before) * sum(after) / len(after)
    if not matched:
        return None
    return current_churn / matched, expected_churn / matched, matched, eligible, comparison_count


def show_result(label, result):
    if result is None:
        print(f"  {label} — too few comparable customers to estimate a change.")
        return
    before, after, matched, eligible, comparison_count = result
    change = 100 * (before - after)
    direction = (
        f"{change:.1f} percentage points lower" if change >= 0.05 else
        f"{-change:.1f} percentage points higher" if change <= -0.05 else
        "about the same"
    )
    print(
        f"  {label} — {before:.1%} historical churn vs. {after:.1%} estimated with the change, {direction}.\n"
        f"    Coverage: {matched:,} of {eligible:,} eligible customers, "
        f"compared with {comparison_count:,} customers already on the alternative."
    )


def main():
    customers = list(load_customers())
    print("1. Free tech support for first-year month-to-month customers")
    first_year = [
        customer for customer in customers
        if customer["contract"] == MONTHLY
        and 0 <= customer["months"] <= 12
        and customer["internet"] in {"DSL", "Fiber_optic"}
    ]
    show_result("Internet customers without tech support",
                compare(first_year, "support", "No", "Yes"))

    print("\n2. Discount to switch from month-to-month to a one-year contract")
    results = []
    for internet, label in INTERNET_LABELS.items():
        for cutoff, months_label in ((12, "first year"), (24, "13–24 months"),
                                     (float("inf"), "25+ months")):
            segment = [
                customer for customer in customers
                if customer["internet"] == internet
                and tenure_band(customer["months"], (12, 24)) == cutoff
            ]
            result = compare(segment, "contract", MONTHLY, "One_year")
            results.append((f"{label}, {months_label}", result))
    results.sort(key=lambda item: item[1][0] - item[1][1] if item[1] else -float("inf"),
                 reverse=True)
    print("  Segments ranked by estimated reduction among customers who switch.")
    for label, result in results:
        show_result(label, result)

    print(
        "\nThese estimates compare historical customers with similar tenure, "
        "internet service and dependent status. Each comparison requires at least "
        f"{MIN_PER_GROUP} customers in each group and applies to the customers covered.\n"
        "Customers chose their plans and add-ons, so other differences may explain "
        "some or all of the gaps. The data cannot tell us how many customers would "
        "take either offer. For a limited-budget rollout, pilot the offers against "
        "a randomly selected group receiving the usual terms before expanding."
    )


if __name__ == "__main__":
    main()
