"""Describe how monthly charges and streaming subscriptions relate to churn."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
SERVICES = (
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
)
STREAMING = ("streamingTV", "streamingMovies")
TENURE_CUTOFFS = (6, 12, 24, 48)


def load_groups():
    price_groups = defaultdict(list)
    streaming_groups = defaultdict(list)
    bill_groups = defaultdict(list)
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            fields = (*SERVICES, *STREAMING, "contract", "tenure", "MonthlyCharges-", "churn")
            if any(row[field].strip() in ("", "?") for field in fields):
                continue

            bill = float(row["MonthlyCharges-"])
            churn = int(row["churn"] == "Yes")
            tenure = int(row["tenure"])
            tenure_band = sum(tenure > cutoff for cutoff in TENURE_CUTOFFS)
            plan = tuple(row[field] for field in (*SERVICES, "contract")) + (tenure_band,)
            addons = tuple(row[field] for field in STREAMING)
            price_groups[plan + addons].append((bill, churn))

            if row["internetService"] != "No":
                streams = int("Yes" in addons)
                streaming_groups[plan].append((streams, churn, bill))
                bill_groups[plan + (int(bill // 5),)].append((streams, churn, bill))

    return price_groups, streaming_groups, bill_groups


def price_slope(groups):
    cross_product = squared_deviation = 0.0
    customers = 0
    for rows in groups.values():
        bills, outcomes = zip(*rows)
        if min(bills) == max(bills):
            continue
        average_bill = mean(bills)
        average_churn = mean(outcomes)
        cross_product += sum((bill - average_bill) * (churn - average_churn)
                             for bill, churn in rows)
        squared_deviation += sum((bill - average_bill) ** 2 for bill in bills)
        customers += len(rows)
    return cross_product / squared_deviation, customers


def streaming_difference(groups):
    churn_gap = bill_gap = total_weight = 0.0
    customers = 0
    for rows in groups.values():
        with_streaming = [(churn, bill) for streams, churn, bill in rows if streams]
        without_streaming = [(churn, bill) for streams, churn, bill in rows if not streams]
        if not with_streaming or not without_streaming:
            continue
        count = len(rows)
        weight = len(with_streaming) * len(without_streaming) / count
        streaming_churn, streaming_bills = zip(*with_streaming)
        other_churn, other_bills = zip(*without_streaming)
        churn_gap += weight * (mean(streaming_churn) - mean(other_churn))
        bill_gap += weight * (mean(streaming_bills) - mean(other_bills))
        total_weight += weight
        customers += count
    if not total_weight:
        return None
    return churn_gap / total_weight, bill_gap / total_weight, customers


def main():
    price_groups, streaming_groups, bill_groups = load_groups()
    slope, price_customers = price_slope(price_groups)
    churn_gap, bill_gap, streaming_customers = streaming_difference(streaming_groups)
    similar_bills = streaming_difference(bill_groups)

    print("Monthly charges and customer churn")
    print("Compared customers with the same services (including streaming) and contract")
    print("length, and similar time with the company.")
    direction = "lower" if slope < 0 else "higher"
    print(f"A $5 higher monthly bill was associated with churn {abs(slope) * 500:.2f}")
    print(f"percentage points {direction} across {price_customers:,} customers")
    print("whose bills varied within those groups. This is a fitted average.")

    print("\nStreaming add-ons and customer churn")
    print("Among internet customers with the same other services and contract length,")
    print("and similar time with the company, customers with TV or movie streaming")
    bill_direction = "less" if bill_gap < 0 else "more"
    churn_direction = "lower" if churn_gap < 0 else "higher"
    print(f"paid ${abs(bill_gap):.2f} {bill_direction} per month on average and had")
    print(f"churn {abs(churn_gap) * 100:.2f} percentage points {churn_direction}")
    print(f"({streaming_customers:,} customers in groups with both options).")
    if similar_bills:
        gap, _, count = similar_bills
        print(f"Within the same $5 monthly bill bands, the churn difference was")
        print(f"{gap * 100:+.2f} percentage points ({count:,} comparable customers).")
    else:
        print("There were no comparable groups with both options in the same $5 bill band.")
    print("These comparisons show associations. They cannot establish how many customers")
    print("would stay after a price cut or whether the streaming bill increase caused churn.")
    print("The streaming comparisons give more weight to groups with more customers")
    print("on both sides. Tenure bands are 0–6, 7–12, 13–24, 25–48, and 49+ months.")


if __name__ == "__main__":
    main()
