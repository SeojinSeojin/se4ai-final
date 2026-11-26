"""Compare monthly bills, streaming subscriptions, and recorded churn."""

import csv
from collections import defaultdict
from math import sqrt
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
SERVICES = (
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
)


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        headers = {
            name.rstrip("+-"): name
            for name in reader.fieldnames
            if not name.endswith("X")
        }
        required = (
            *SERVICES, "streamingTV", "streamingMovies", "contract",
            "tenure", "MonthlyCharges", "churn",
        )
        for row in reader:
            values = {name: row[headers[name]].strip() for name in required}
            if any(value in {"", "?"} for value in values.values()):
                continue
            yield values


def price_comparison(groups):
    """Fit a common bill slope after removing each group's averages."""
    cross_product = bill_variation = 0.0
    customers = 0
    for group in groups.values():
        count = len(group)
        mean_bill = sum(bill for bill, _ in group) / count
        mean_churn = sum(churn for _, churn in group) / count
        variation = sum((bill - mean_bill) ** 2 for bill, _ in group)
        if count < 2 or variation < 1e-9:
            continue
        bill_variation += variation
        cross_product += sum(
            (bill - mean_bill) * (churn - mean_churn) for bill, churn in group
        )
        customers += count
    if not customers:
        return None
    return 100 * cross_product / bill_variation, sqrt(bill_variation / customers), customers


def streaming_comparison(groups):
    """Average within-group gaps, emphasizing groups with both choices."""
    total_weight = churn_gap = bill_gap = 0.0
    customers = 0
    for without, with_streaming in groups.values():
        if not without or not with_streaming:
            continue
        n_without, n_with = len(without), len(with_streaming)
        weight = n_without * n_with / (n_without + n_with)
        churn_gap += weight * (
            sum(churn for _, churn in with_streaming) / n_with
            - sum(churn for _, churn in without) / n_without
        )
        bill_gap += weight * (
            sum(bill for bill, _ in with_streaming) / n_with
            - sum(bill for bill, _ in without) / n_without
        )
        total_weight += weight
        customers += n_without + n_with
    if not customers:
        return None
    return 100 * churn_gap / total_weight, bill_gap / total_weight, customers


def main():
    price_groups = defaultdict(list)
    streaming_groups = defaultdict(lambda: ([], []))
    similar_bill_groups = defaultdict(lambda: ([], []))
    customer_count = 0
    for customer in read_customers():
        customer_count += 1
        bill = float(customer["MonthlyCharges"])
        churn = customer["churn"] == "Yes"
        tenure = int(customer["tenure"])
        tenure_band = sum(tenure >= cutoff for cutoff in (6, 12, 24, 48))
        base = tuple(customer[name] for name in (*SERVICES, "contract")) + (tenure_band,)
        add_ons = (customer["streamingTV"], customer["streamingMovies"])
        price_groups[base + add_ons].append((bill, churn))

        if customer["internetService"] != "No":
            streams = int("Yes" in add_ons)
            streaming_groups[base][streams].append((bill, churn))
            similar_bill_groups[base + (int(bill // 5),)][streams].append((bill, churn))

    print(f"Telco churn review | {customer_count:,} customer records with usable data")
    print("Comparisons group customers by contract and similar time with the company.")
    print("\n1. How much does the monthly bill matter for the same services?")
    price = price_comparison(price_groups)
    if price:
        slope, spread, count = price
        direction = "higher" if slope >= 0 else "lower"
        print(
            f"   For identical recorded service packages, including streaming, each $1 higher "
            f"monthly bill was associated\n   with churn {abs(slope):.2f} percentage points "
            f"{direction} ({count:,} customers in groups with varying bills)."
        )
        print(f"   Bills typically varied by about ${spread:.2f} around each group’s average.")
    else:
        print("   There were too few comparable customers with different bills.")

    print("\n2. Do streaming add-ons help retention despite the higher bill?")
    streaming = streaming_comparison(streaming_groups)
    if streaming:
        gap, bill_gap, count = streaming
        direction = "higher" if gap >= 0 else "lower"
        bill_direction = "higher" if bill_gap >= 0 else "lower"
        print(
            f"   Among internet customers with the same other services, those with TV or movies "
            f"(or both) had\n   {abs(gap):.2f} percentage points {direction} churn and "
            f"monthly bills ${abs(bill_gap):.2f} {bill_direction}\n   on average "
            f"({count:,} customers in groups with both choices)."
        )
    else:
        print("   There were too few comparable internet customers with both streaming choices.")
    similar_bill = streaming_comparison(similar_bill_groups)
    if similar_bill:
        gap, _, count = similar_bill
        print(
            f"   Comparing customers in the same $5 monthly bill bands, the churn gap for "
            f"streaming\n   was {gap:+.2f} percentage points ({count:,} customers). "
            "This comparison uses a different mix of customers."
        )

    else:
        print(
            "   No comparable group had both streaming choices in the same $5 bill band.\n"
            "   The data cannot separate the effect of streaming from the effect of its price."
        )

    print(
        "\nThese are patterns in historical records. Customer preferences, discounts and "
        "other differences\ncan affect the results, so the figures cannot establish what "
        "a price change or streaming offer would do."
    )


if __name__ == "__main__":
    main()
