"""Compare churn among Telco customers with similar plans and tenure."""

from collections import defaultdict
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
SERVICES = (
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
)
STREAMING = ("streamingTV", "streamingMovies")


def compare(pairs):
    """Average within-group contrasts, weighting by overlap between sides."""
    weight_sum = first_rate = second_rate = bill_gap = customers = groups = 0
    for first, second in pairs:
        if not first or not second:
            continue
        weight = len(first) * len(second) / (len(first) + len(second))
        first_rate += weight * sum(churn for _, churn, _ in first) / len(first)
        second_rate += weight * sum(churn for _, churn, _ in second) / len(second)
        bill_gap += weight * (
            sum(bill for bill, _, _ in second) / len(second)
            - sum(bill for bill, _, _ in first) / len(first)
        )
        weight_sum += weight
        customers += len(first) + len(second)
        groups += 1
    if not weight_sum:
        return None
    return (
        100 * first_rate / weight_sum,
        100 * second_rate / weight_sum,
        bill_gap / weight_sum,
        customers,
        groups,
    )


def price_pairs(groups):
    for records in groups.values():
        midpoint = median(bill for bill, _, _ in records)
        yield (
            [record for record in records if record[0] < midpoint],
            [record for record in records if record[0] > midpoint],
        )


def streaming_pairs(groups):
    for records in groups.values():
        yield (
            [record for record in records if not record[2]],
            [record for record in records if record[2]],
        )


def report(result, first_label, second_label):
    if result is None:
        print("  There were no groups with customers on both sides.")
        return
    first, second, bill_gap, customers, groups = result
    change = second - first
    print(f"  Churn was {first:.1f}% for {first_label} and {second:.1f}% for "
          f"{second_label} ({change:+.1f} percentage points).")
    print(f"  The second group paid ${abs(bill_gap):.2f} "
          f"{'more' if bill_gap >= 0 else 'less'} per month on average.")
    print(f"  Based on {customers:,} customers across {groups:,} comparable groups.")


def main():
    rows = ezr.csv(str(DATA))
    columns = {name: i for i, name in enumerate(next(rows)) if not name.endswith("X")}
    plan_columns = [columns[name] for name in (*SERVICES, "contract")]
    tv_col, movies_col = (columns[name] for name in STREAMING)
    bill_col, churn_col, tenure_col = (
        columns[name] for name in ("MonthlyCharges-", "churn", "tenure")
    )
    by_plan = defaultdict(list)
    by_stream_plan = defaultdict(list)
    by_stream_plan_and_bill = defaultdict(list)
    by_stream_plan_and_close_bill = defaultdict(list)
    eligible = internet_customers = 0

    for row in rows:
        plan = tuple(row[i] for i in plan_columns)
        tv, movies = row[tv_col], row[movies_col]
        bill, churn, tenure = row[bill_col], row[churn_col], row[tenure_col]
        if ("?" in (*plan, tv, movies) or churn not in ("Yes", "No")
                or not isinstance(bill, (int, float))
                or not isinstance(tenure, (int, float))):
            continue
        tenure_band = sum(tenure >= start for start in (3, 7, 13, 25, 49))
        key = (*plan, tenure_band)
        record = (bill, churn == "Yes", "Yes" in (tv, movies))
        by_plan[(*key, tv, movies)].append(record)
        eligible += 1
        if tv in ("Yes", "No") and movies in ("Yes", "No"):
            by_stream_plan[key].append(record)
            by_stream_plan_and_bill[(*key, int(bill // 10))].append(record)
            by_stream_plan_and_close_bill[(*key, int(bill // 5))].append(record)
            internet_customers += 1

    print("1. How much does the monthly price matter for the same services?")
    report(compare(price_pairs(by_plan)), "lower-paying customers", "higher-paying customers")
    print(f"  Compared prices below and above the middle price in each group "
          f"of customers with the same services, contract type and similar tenure "
          f"({eligible:,} customers eligible).")

    print("\n2. Do streaming add-ons help retain customers?")
    print(f"  Among {internet_customers:,} internet customers, compared those with "
          "TV streaming, movie streaming or both against those with neither.")
    print("  Same other services, contract type and similar tenure")
    report(compare(streaming_pairs(by_stream_plan)),
           "customers without streaming", "customers with streaming")
    print("  Also within the same $10 monthly bill band")
    report(compare(streaming_pairs(by_stream_plan_and_bill)),
           "customers without streaming", "customers with streaming")
    print("  Using narrower $5 monthly bill bands")
    report(compare(streaming_pairs(by_stream_plan_and_close_bill)),
           "customers without streaming", "customers with streaming")
    print("\nThese are comparisons of existing customers. The similar-bill comparison "
          "covers a smaller group, and streaming customers can still pay more "
          "within a bill band. The data cannot isolate what a price change or "
          "adding streaming would do to churn.")


if __name__ == "__main__":
    main()
