"""Compare churn by monthly bill and streaming among similar telco customers."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import ezr
from demo_telco_03_remember import churn_rate

BILL = "MonthlyCharges-"
SERVICES = (
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
)
STREAMING = ("streamingTV", "streamingMovies")


def grouped(rows, services, match_bill=False):
    groups = defaultdict(list)
    for row in rows:
        months = row["tenure"]
        tenure_band = sum(months >= cutoff for cutoff in (6, 12, 24, 48))
        key = (*(row[field] for field in services), row["contract"], tenure_band)
        if match_bill:
            key += (int(row[BILL] // 5),)
        groups[key].append(row)
    return groups.values()


def compare(groups, split):
    totals = [0.0] * 4
    weight_sum = customers = 0
    for rows in groups:
        low, high = split(rows)
        if not low or not high:
            continue
        weight = len(low) * len(high) / (len(low) + len(high))
        values = [churn_rate(Counter(row["churn"] for row in group))
                  for group in (low, high)]
        values.extend(mean(row[BILL] for row in group) for group in (low, high))
        for i, value in enumerate(values):
            totals[i] += weight * value
        weight_sum += weight
        customers += len(low) + len(high)
    if not weight_sum:
        return None
    return customers, [value / weight_sum for value in totals]


def split_by_bill(rows):
    cutoff = median(row[BILL] for row in rows)
    return ([row for row in rows if row[BILL] <= cutoff],
            [row for row in rows if row[BILL] > cutoff])


def split_by_streaming(rows):
    return tuple([row for row in rows
                  if any(row[field] == "Yes" for field in STREAMING) == enabled]
                 for enabled in (False, True))


def report(result, low_label, high_label):
    customers, (low_rate, high_rate, low_bill, high_bill) = result
    print(f"  {low_label} — {low_rate:.1%} left, average bill ${low_bill:.2f}/month")
    print(f"  {high_label} — {high_rate:.1%} left, average bill ${high_bill:.2f}/month")
    print(f"  Churn difference (second group minus first) "
          f"{100 * (high_rate - low_rate):+.1f} percentage points "
          f"across {customers:,} customers in comparable groups.")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    names = next(source)
    fields = (*SERVICES, *STREAMING, "contract", "tenure", BILL)
    rows = [dict(zip(names, values)) for values in source]
    rows = [row for row in rows if row["churn"] in ("Yes", "No")
            and all(row[field] not in ("?", "") for field in fields)]

    print("How much does the monthly bill matter for customers with the same services?")
    print("Within each group, we compare bills above the median with bills at or below it.")
    price = compare(grouped(rows, SERVICES + STREAMING), split_by_bill)
    if price:
        report(price, "Lower bills", "Higher bills")
        _, (low_rate, high_rate, low_bill, high_bill) = price
        direction = "higher" if high_rate >= low_rate else "lower"
        print(f"  For the observed ${high_bill - low_bill:.2f} monthly price gap, "
              f"churn was {100 * abs(high_rate - low_rate):.1f} points {direction}.")
    else:
        print("No comparable customers paid different prices.")

    internet = [row for row in rows if row["internetService"] != "No"
                and all(row[field] in ("Yes", "No") for field in STREAMING)]
    print("\nDo streaming add-ons help customers stay, even with a higher bill?")
    streaming = compare(grouped(internet, SERVICES), split_by_streaming)
    if streaming:
        report(streaming, "No streaming add-ons", "Streaming TV, movies or both")
    else:
        print("No comparable groups included customers with and without streaming.")
    print("Comparing customers in the same $5 monthly bill band as well")
    same_bill = compare(grouped(internet, SERVICES, match_bill=True), split_by_streaming)
    if same_bill:
        report(same_bill, "No streaming add-ons", "Streaming TV, movies or both")
    else:
        print("  No group included customers with and without streaming at similar prices. "
              "These records cannot tell us whether the churn gap comes from the "
              "higher bill, streaming itself, or other differences between customers.")

    print("\nEach comparison matches customers on the listed services, contract type "
          "and time with the company (under 6, 6–11, 12–23, 24–47 or 48+ months). "
          "Groups with more customers on both sides count more.")
    print("These are patterns in existing customer records. They cannot establish "
          "how many customers would stay after a price cut or a streaming offer.")


if __name__ == "__main__":
    main()
