"""Compare observed churn across monthly prices and streaming choices."""

from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
SERVICES = (
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
)
STREAMING = ("streamingTV", "streamingMovies")
MIN_GROUP = 5


def compare(groups, split):
    """Pool within-group contrasts, weighting by the number of comparable customers."""
    totals = ezr.Num(), ezr.Num(), ezr.Num()
    variance = matched = eligible = 0
    for customers in groups.values():
        eligible += len(customers)
        lower, higher = split(customers)
        if min(len(lower), len(higher)) < MIN_GROUP:
            continue
        counts = len(lower), len(higher)
        weight = min(counts)
        churn_counts = tuple(sum(churn for _, churn, _ in side) for side in (lower, higher))
        lower_rate, higher_rate = (churns / count for churns, count in zip(churn_counts, counts))
        bill_gap = (
            sum(bill for bill, _, _ in higher) / counts[1]
            - sum(bill for bill, _, _ in lower) / counts[0]
        )
        for column, value in zip(totals, (lower_rate, higher_rate, bill_gap)):
            ezr.add(column, value, inc=weight)
        variance += weight**2 * sum(
            (churns + 0.5) * (count - churns + 0.5) / ((count + 1)**2 * (count + 2))
            for count, churns in zip(counts, churn_counts)
        )
        matched += sum(counts)

    if not matched:
        return None
    lower_rate, higher_rate, bill_gap = map(ezr.mid, totals)
    margin = 1.96 * sqrt(variance) / totals[0].n
    return lower_rate, higher_rate, bill_gap, margin, matched, eligible


def by_price(customers):
    cutoff = median(bill for bill, _, _ in customers)
    return (
        [row for row in customers if row[0] <= cutoff],
        [row for row in customers if row[0] > cutoff],
    )


def by_streaming(customers):
    return (
        [row for row in customers if not row[2]],
        [row for row in customers if row[2]],
    )


def report(result, lower_label, higher_label):
    if result is None:
        print("Too few comparable customers to estimate this difference.")
        return
    lower, higher, bill_gap, margin, matched, eligible = result
    gap = higher - lower
    print(f"  {lower_label}: {lower:.1%} churn. {higher_label}: {higher:.1%} churn.")
    print(f"  The second group paid ${abs(bill_gap):.2f} "
          f"{'more' if bill_gap >= 0 else 'less'} per month on average.")
    print(f"  Churn difference: {100 * gap:+.1f} percentage points "
          f"(approximate 95% interval {100 * (gap - margin):+.1f} to "
          f"{100 * (gap + margin):+.1f}).")
    print(f"  {matched:,} of {eligible:,} eligible customers were in comparable groups.")
    if abs(gap) <= margin:
        print("  Churn could be slightly higher or lower. The difference is unclear.")
    else:
        direction = "higher" if gap > 0 else "lower"
        print(f"  Churn was {direction} in the second group.")


def main():
    rows = ezr.csv(str(DATA))
    header = next(rows)
    columns = {name.rstrip("+-"): i for i, name in enumerate(header) if not name.endswith("X")}
    price_groups = defaultdict(list)
    streaming_groups = defaultdict(list)

    for row in rows:
        services = tuple(row[columns[name]] for name in SERVICES)
        streaming = tuple(row[columns[name]] for name in STREAMING)
        bill, churn, tenure, contract = (
            row[columns[name]] for name in ("MonthlyCharges", "churn", "tenure", "contract")
        )
        if "?" in (*services, *streaming, bill, churn, tenure, contract):
            continue
        key = services, contract, tenure // 6
        customer = bill, churn == "Yes", "Yes" in streaming
        price_groups[key, streaming].append(customer)
        if services[SERVICES.index("internetService")] in ("DSL", "Fiber_optic"):
            streaming_groups[key].append(customer)

    print("1. How does the monthly bill relate to churn among customers with the same services?")
    report(compare(price_groups, by_price), "At or below the group’s median bill", "Above the median")

    print("\n2. Do customers with streaming churn less despite paying more?")
    report(compare(streaming_groups, by_streaming), "No streaming", "TV or movies or both")
    print("  This comparison includes the higher bills that may come with streaming.")
    print("  The data cannot tell us how much of the difference comes from the bill itself.")

    print("\nEach comparison matches customers on their listed phone and internet services,")
    print("contract type and six-month tenure bands. The price comparison also matches")
    print("the exact streaming package. The streaming comparison covers internet customers.")
    print("We require at least five customers on each side and give more weight to groups")
    print("with more customers on both sides. The ranges reflect sampling uncertainty.")
    print("These records show associations. They cannot tell us what would happen if")
    print("we changed a customer’s price or added streaming to their plan.")


if __name__ == "__main__":
    main()
