"""Compare observed churn within groups of customers with similar plans."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
BASE_SERVICES = (
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
)
STREAMING = ("streamingTV", "streamingMovies")
TENURE_CUTOFFS = (3, 12, 24, 48)


def load_customers():
    needed = BASE_SERVICES + STREAMING + ("contract", "tenure", "MonthlyCharges-", "churn")
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            if any(row[column].strip() in {"", "?"} for column in needed):
                continue
            services = tuple(row[column] for column in BASE_SERVICES)
            streaming = tuple(row[column] for column in STREAMING)
            months = int(row["tenure"])
            tenure_band = sum(months >= cutoff for cutoff in TENURE_CUTOFFS)
            plan = services + (row["contract"], tenure_band)
            yield plan, streaming, float(row["MonthlyCharges-"]), row["churn"] == "Yes"


def compare(groups):
    """Average within-group contrasts, giving more weight to balanced groups."""
    weight_sum = left_rate = right_rate = bill_gap = 0
    left_total = right_total = group_count = 0
    for left, right in groups:
        if not left or not right:
            continue
        a, b = len(left), len(right)
        weight = a * b / (a + b)
        left_rate += weight * sum(churn for _, churn in left) / a
        right_rate += weight * sum(churn for _, churn in right) / b
        bill_gap += weight * (sum(bill for bill, _ in right) / b - sum(bill for bill, _ in left) / a)
        weight_sum += weight
        left_total += a
        right_total += b
        group_count += 1
    if not weight_sum:
        return None
    return (100 * left_rate / weight_sum, 100 * right_rate / weight_sum,
            bill_gap / weight_sum, left_total, right_total, group_count)


def split_prices(groups):
    for customers in groups.values():
        midpoint = median(bill for bill, _ in customers)
        yield ([item for item in customers if item[0] < midpoint],
               [item for item in customers if item[0] > midpoint])


def describe(result, left_label, right_label):
    if result is None:
        print("There were no comparable groups for this comparison.")
        return
    left, right, gap, a, b, groups = result
    print(f"  {left_label.capitalize()} had {left:.1f}% churn and {right_label} had "
          f"{right:.1f}% churn ({right - left:+.1f} percentage points).")
    print(f"  Average monthly bill difference from first to second group: {gap:+.2f} dollars.")
    print(f"  Based on {a:,} and {b:,} customers across {groups:,} comparable groups.")


def main():
    prices = defaultdict(list)
    streaming_groups = defaultdict(lambda: ([], []))
    similar_bills = defaultdict(lambda: ([], []))
    count = 0
    for plan, streaming, bill, churn in load_customers():
        count += 1
        prices[plan + streaming].append((bill, churn))
        if plan[2] not in {"DSL", "Fiber_optic"}:
            continue
        has_streaming = "Yes" in streaming
        streaming_groups[plan][has_streaming].append((bill, churn))
        similar_bills[plan + (int(bill // 5),)][has_streaming].append((bill, churn))

    print(f"Customer churn analysis ({count:,} usable records)")
    print("Comparisons use the same contract type and similar time with the company.")
    print("Churn rates are weighted toward groups with more customers on both sides.")

    print("\n1. How does the monthly bill relate to churn for the same services?")
    print("  Within each group with identical services, including streaming, compare bills")
    print("  below and above that group's median. Bills at the median are omitted.")
    describe(compare(split_prices(prices)), "customers with lower bills", "customers with higher bills")

    print("\n2. How does streaming relate to churn and to the monthly bill?")
    print("  Among internet customers on the same other services, compare customers with")
    print("  neither streaming add-on with customers who have streaming TV, movies, or both.")
    describe(compare(streaming_groups.values()), "customers without streaming", "customers with streaming")
    print("  Repeat within the same $5 monthly bill ranges to compare customers paying similar amounts.")
    same_bill = compare(similar_bills.values())
    describe(same_bill, "customers without streaming", "customers with streaming")
    if same_bill is None:
        print("  The data cannot separate the role of streaming from the role of its higher bill.")
    else:
        print("  The similar-bill comparison covers only groups where both choices occur.")
    print("  The monthly bill is the current charge. Lifetime charges also reflect time as a customer.")
    print("  These comparisons show associations. They cannot establish what would happen")
    print("  if the company changed prices or offered streaming to customers.")


if __name__ == "__main__":
    main()
