"""Estimate churn differences using comparable groups in the telco CSV."""

import csv
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "Month_to_month"
MIN_COMPARISON = 5
MIN_SEGMENT = 30
MIN_COVERAGE = 0.70
TENURE_BANDS = ((0, 12), (13, 24), (25, 48), (49, 72))
INTERNET_LABELS = {
    "DSL": "DSL",
    "Fiber_optic": "fiber",
    "No": "no internet service",
}


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            # MOOT marks tenure symbolic by name, but its values count months.
            if row["tenure"].strip() in {"", "?"} or row["churn"] not in {"Yes", "No"}:
                continue
            row["months"] = int(row["tenure"])
            row["left"] = row["churn"] == "Yes"
            yield row


def compare(target, comparison, match_key):
    """Weight comparison rates by the mix of customers eligible for the offer."""
    groups = defaultdict(list)
    for customer in comparison:
        key = match_key(customer)
        if "?" not in key and "" not in key:
            groups[key].append(customer["left"])

    rates = {
        key: sum(outcomes) / len(outcomes)
        for key, outcomes in groups.items()
        if len(outcomes) >= MIN_COMPARISON
    }
    matched = [customer for customer in target if match_key(customer) in rates]
    if not matched:
        return None

    observed = sum(customer["left"] for customer in matched) / len(matched)
    benchmark = sum(rates[match_key(customer)] for customer in matched) / len(matched)
    return observed, benchmark, len(matched), len(target)


def describe(result):
    observed, benchmark, matched, total = result
    change = 100 * (observed - benchmark)
    direction = "lower" if change >= 0 else "higher"
    return (
        f"{abs(change):.1f} percentage points {direction} "
        f"({observed:.1%} vs. {benchmark:.1%} churn, "
        f"{matched:,} of {total:,} eligible customers matched)"
    )


def support_key(customer):
    return customer["months"] // 3, customer["internetService"], customer["onlineSecurity"]


def contract_key(customer):
    return customer["months"] // 6, customer["techSupport"]


def main():
    customers = list(load_customers())
    monthly = [customer for customer in customers if customer["contract"] == MONTHLY]
    annual = [customer for customer in customers if customer["contract"] == "One_year"]

    print("1. Free tech support in the first year")
    first_year = [
        customer for customer in monthly
        if 0 <= customer["months"] <= 12 and customer["internetService"] in {"DSL", "Fiber_optic"}
    ]
    result = compare(
        [customer for customer in first_year if customer["techSupport"] == "No"],
        [customer for customer in first_year if customer["techSupport"] == "Yes"],
        support_key,
    )
    if result:
        print(f"Churn was {describe(result)} among customers with support, after matching.")
    else:
        print("There were too few comparable customers to estimate a churn difference.")
    print("The offer group is month-to-month internet customers with 0–12 months of")
    print("tenure who lack tech support. The comparison accounts for tenure, internet")
    print("type, and whether customers have online security.")

    print("\n2. Discount to switch to a one-year contract")
    ranked = []
    omitted = 0
    for low, high in TENURE_BANDS:
        for internet, label in INTERNET_LABELS.items():
            target, comparison = (
                [customer for customer in group
                 if low <= customer["months"] <= high and customer["internetService"] == internet]
                for group in (monthly, annual)
            )
            result = compare(target, comparison, contract_key)
            if not result or result[2] < MIN_SEGMENT or result[2] / result[3] < MIN_COVERAGE:
                omitted += 1
                continue
            ranked.append((result[0] - result[1], f"{label}, {low}–{high} months", result))

    ranked.sort(reverse=True)
    if ranked:
        print("Segments ranked by how much lower churn was for comparable one-year customers:")
    else:
        print("No segment had enough comparable customers for a ranking.")
    for rank, (_, label, result) in enumerate(ranked, start=1):
        print(f"{rank}. {label} — {describe(result)}")
    print(f"Within each segment, the comparison accounts for tenure and tech support.")
    print(f"{omitted} segments were left out because fewer than {MIN_SEGMENT} customers")
    print(f"or less than {MIN_COVERAGE:.0%} of the eligible group had a comparison.")

    print("\nThese are historical comparisons. The churn reduction from either offer")
    print("remains unknown because customers chose their plans and add-ons. A small")
    print("randomized offer test can measure the actual reduction before wider rollout.")


if __name__ == "__main__":
    main()
