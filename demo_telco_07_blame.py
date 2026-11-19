"""Compare monthly bills, streaming subscriptions, and churn in the telco data."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
BILL = "MonthlyCharges-"
SERVICES = (
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
)
STREAMING = ("streamingTV", "streamingMovies")
REQUIRED = (*SERVICES, *STREAMING, "contract", "tenure", BILL, "churn")


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        customers = []
        skipped = 0
        for record in reader:
            if any(record[name] is None or record[name].strip() in ("", "?")
                   for name in REQUIRED):
                skipped += 1
                continue
            row = {name: record[name].strip() for name in REQUIRED}
            row[BILL] = float(row[BILL])
            # Tenure is stored as a symbolic column in this MOOT export,
            # but its values represent months and are useful in bands.
            months = int(row["tenure"])
            row["tenure"] = sum(months > cutoff for cutoff in (6, 12, 24, 48))
            row["churn"] = row["churn"] == "Yes"
            customers.append(row)
    return customers, skipped


def plan_groups(customers, match_streaming=False, match_bill=False):
    fields = (*SERVICES, "contract", "tenure")
    if match_streaming:
        fields += STREAMING

    groups = defaultdict(list)
    for row in customers:
        key = tuple(row[field] for field in fields)
        if match_bill:
            key += (int(row[BILL] // 5),)
        groups[key].append(row)
    return groups.values()


def price_pairs(groups):
    for group in groups:
        typical_bill = median(row[BILL] for row in group)
        yield ([row for row in group if row[BILL] < typical_bill],
               [row for row in group if row[BILL] > typical_bill])


def streaming_pairs(groups, count):
    for group in groups:
        yield ([row for row in group if all(row[field] == "No" for field in STREAMING)],
               [row for row in group
                if all(row[field] in ("Yes", "No") for field in STREAMING)
                and sum(row[field] == "Yes" for field in STREAMING) == count])


def report(label, pairs):
    # Give each plan the same weight on both sides. The smaller side
    # determines the weight so groups with weak overlap count less.
    total_weight = total_left = total_right = 0
    left_rate = right_rate = bill_gap = 0.0
    for left, right in pairs:
        if not left or not right:
            continue
        weight = min(len(left), len(right))
        total_weight += weight
        total_left += len(left)
        total_right += len(right)
        left_rate += weight * mean(row["churn"] for row in left)
        right_rate += weight * mean(row["churn"] for row in right)
        bill_gap += weight * (mean(row[BILL] for row in right)
                              - mean(row[BILL] for row in left))

    if not total_weight:
        print(f"{label} had no comparable customers.")
        return

    left_rate /= total_weight
    right_rate /= total_weight
    bill_gap /= total_weight
    churn_gap = (right_rate - left_rate) * 100
    print(f"{label} showed {left_rate:.1%} vs. {right_rate:.1%} churn "
          f"({churn_gap:+.1f} percentage points) with a "
          f"${abs(bill_gap):.2f} {'higher' if bill_gap >= 0 else 'lower'} "
          f"average monthly bill.")
    print(f"  Based on {total_left:,} customers on the first side and "
          f"{total_right:,} on the second.")


def main():
    customers, skipped = read_customers()
    internet_customers = [
        row for row in customers if row["internetService"] in ("DSL", "Fiber_optic")
    ]
    print(f"Customer churn and monthly bills | {len(customers):,} usable records "
          f"({skipped:,} skipped for missing comparison data)")
    print()
    print("1. Do customers with the same services churn more when they pay more?")
    report("Comparing below-typical with above-typical bills for the same plan",
           price_pairs(plan_groups(customers, match_streaming=True)))

    print()
    print("2. Does adding streaming help retention once the bill goes up?")
    for count, label in ((1, "one streaming add-on"), (2, "both streaming add-ons")):
        report(f"Comparing no streaming with {label}",
               streaming_pairs(plan_groups(internet_customers), count))
        report(f"Within the same $5 monthly bill band, comparing no streaming with {label}",
               streaming_pairs(plan_groups(internet_customers, match_bill=True), count))

    print()
    print("Comparisons match customers on their other services, contract term and "
          "time with the company (0–6, 7–12, 13–24, 25–48 or 49+ months). "
          "The first comparison also matches streaming and excludes bills tied "
          "at the group median. Streaming comparisons use internet customers. "
          "The monthly bill includes add-ons.")
    print("Each comparison gives more weight to plans with more customers on both sides. "
          "The streaming and price effects cannot be separated with these comparisons. "
          "These records show associations and cannot establish what a price "
          "change or a streaming offer would do to churn.")


if __name__ == "__main__":
    main()
