"""Compare churn and monthly bills within groups of similar telco customers."""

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


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            required = (
                *BASE_SERVICES, *STREAMING, "contract", "tenure",
                "MonthlyCharges-", "churn",
            )
            if any(row[field].strip() in {"?", ""} for field in required):
                continue
            bill = float(row["MonthlyCharges-"])
            months = int(row["tenure"])
            tenure_band = sum(months >= cutoff for cutoff in (6, 12, 24, 48))
            group = tuple(row[field] for field in BASE_SERVICES)
            group += (row["contract"], tenure_band)
            streaming = tuple(row[field] for field in STREAMING)
            yield group, streaming, bill, row["churn"] == "Yes"


def compare(groups):
    """Average within-group differences, emphasizing groups with both choices."""
    weight_sum = low_churn = high_churn = bill_gap = 0.0
    customers = matched_groups = 0
    for low, high in groups:
        if not low or not high:
            continue
        n_low, n_high = len(low), len(high)
        weight = n_low * n_high / (n_low + n_high)
        weight_sum += weight
        low_churn += weight * sum(churn for _, churn in low) / n_low
        high_churn += weight * sum(churn for _, churn in high) / n_high
        bill_gap += weight * (
            sum(bill for bill, _ in high) / n_high
            - sum(bill for bill, _ in low) / n_low
        )
        customers += n_low + n_high
        matched_groups += 1
    if not matched_groups:
        return None
    return (
        100 * low_churn / weight_sum, 100 * high_churn / weight_sum,
        bill_gap / weight_sum, customers, matched_groups,
    )


def price_groups(groups):
    for customers in groups.values():
        middle = median(bill for bill, _ in customers)
        yield (
            [pair for pair in customers if pair[0] < middle],
            [pair for pair in customers if pair[0] > middle],
        )


def show(result, first, second):
    if result is None:
        print("  The data had no comparable groups with both choices.")
        return
    low, high, bill_gap, customers, groups = result
    print(f"  Churn was {low:.1f}% {first} and {high:.1f}% {second} "
          f"({high - low:+.1f} percentage points).")
    bill_change = f"+${bill_gap:.2f}" if bill_gap >= 0 else f"-${-bill_gap:.2f}"
    print(f"  Monthly bill difference for the second group was {bill_change}.")
    print(f"  Based on {customers:,} customers across {groups:,} comparable groups.")


def main():
    same_services = defaultdict(list)
    streaming_groups = defaultdict(lambda: ([], []))
    similar_bills = defaultdict(lambda: ([], []))
    for group, streaming, bill, churn in read_customers():
        same_services[group, streaming].append((bill, churn))
        if group[2] == "No":
            continue
        has_streaming = "Yes" in streaming
        streaming_groups[group][has_streaming].append((bill, churn))
        similar_bills[group, int(bill // 5)][has_streaming].append((bill, churn))

    print("1. How much do monthly charges matter for the same services?")
    show(compare(price_groups(same_services)), "below the group median bill",
         "above it")
    print("  Groups share the same services, including streaming, contract "
          "type, and time as a customer (in bands). Median ties are omitted.")

    print("\n2. Do streaming add-ons help retention when they raise the bill?")
    print("  Among internet customers with the same other services, contract "
          "type, and time as a customer (in bands):")
    overall = compare(streaming_groups.values())
    at_similar_bills = compare(similar_bills.values())
    show(overall, "without streaming", "with TV or movie streaming")
    print("  Among comparable customers whose bills also fell in the same $5 band:")
    show(at_similar_bills, "without streaming", "with TV or movie streaming")
    if at_similar_bills is None:
        print("  That leaves us unable to tell whether the higher churn is "
              "linked to streaming itself or to the higher bill.")
    print("\nThese are comparisons of existing customers. They cannot show "
          "what would happen if you changed prices or offered streaming.")


if __name__ == "__main__":
    main()
