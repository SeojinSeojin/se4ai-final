"""Compare churn and bills within groups of similar telecom customers."""

from collections import defaultdict
from pathlib import Path
from statistics import mean

import ezr


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
SERVICES = (
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
)
STREAMING = ("streamingTV", "streamingMovies")
CONTEXT = ("contract", "paperlessBilling", "paymentMethod")


def tenure_band(months):
    """Keep new customers separate, then group by time with the provider."""
    return sum(months > cutoff for cutoff in (3, 12, 24, 48))


def price_comparison(groups):
    """Fit a common slope after subtracting each group's average bill and churn."""
    cross_product = bill_variation = 0
    customers = 0
    for group in groups.values():
        bills, churn = zip(*group)
        if min(bills) == max(bills):
            continue
        average_bill, average_churn = mean(bills), mean(churn)
        cross_product += sum(
            (bill - average_bill) * (left - average_churn)
            for bill, left in group
        )
        bill_variation += sum((bill - average_bill) ** 2 for bill in bills)
        customers += len(group)
    if not customers:
        return None
    return (
        100 * cross_product / bill_variation,
        (bill_variation / customers) ** 0.5,
        customers,
    )


def streaming_comparison(groups):
    """Use the same group weights for both streaming and non-streaming rates."""
    weights = []
    weighted_values = []
    customers = 0
    for without, with_streaming in groups.values():
        if not without or not with_streaming:
            continue
        n0, n1 = len(without), len(with_streaming)
        weight = n0 * n1 / (n0 + n1)
        bill0, churn0 = map(mean, zip(*without))
        bill1, churn1 = map(mean, zip(*with_streaming))
        weights.append(weight)
        weighted_values.append((weight * churn0, weight * churn1, weight * (bill1 - bill0)))
        customers += n0 + n1
    if not customers:
        return None
    churn0, churn1, bill_gap = (
        sum(values) / sum(weights) for values in zip(*weighted_values)
    )
    return churn0, churn1, bill_gap, customers


def main():
    rows = ezr.csv(str(DATA))
    columns = {name: i for i, name in enumerate(next(rows)) if not name.endswith("X")}
    price_groups = defaultdict(list)
    streaming_groups = defaultdict(lambda: ([], []))

    for row in rows:
        base = tuple(row[columns[name]] for name in SERVICES + CONTEXT)
        add_ons = tuple(row[columns[name]] for name in STREAMING)
        tenure, bill, churn = (
            row[columns[name]] for name in ("tenure", "MonthlyCharges-", "churn")
        )
        if "?" in (*base, *add_ons, tenure, bill, churn):
            continue
        context = (*base, tenure_band(int(tenure)))
        observation = (bill, churn == "Yes")
        price_groups[context + add_ons].append(observation)
        if all(value in ("Yes", "No") for value in add_ons):
            streaming_groups[context]["Yes" in add_ons].append(observation)

    print("Monthly bill and churn")
    price = price_comparison(price_groups)
    if price:
        points, spread, count = price
        direction = "higher" if points >= 0 else "lower"
        print(f"  A $1 higher monthly bill was associated with {abs(points):.2f} percentage")
        print(f"  points {direction} churn among customers with the same services, including")
        print(f"  streaming, and similar account terms ({count:,} customers).")
        print(f"  Bills typically varied by about ${spread:.2f} around their group averages")
        print("  (within-group standard deviation).")
    else:
        print("  There were too few comparable bills to estimate the difference.")

    print("\nStreaming add-ons and churn")
    streaming = streaming_comparison(streaming_groups)
    if streaming:
        without, with_streaming, bill_gap, count = streaming
        print(f"  Among comparable internet customers, churn was {with_streaming:.1%} with")
        print(f"  one or both streaming add-ons and {without:.1%} without them")
        print(f"  ({100 * (with_streaming - without):+.2f} percentage points, {count:,} customers).")
        print(f"  Streaming customers paid ${abs(bill_gap):.2f} "
              f"{'more' if bill_gap >= 0 else 'less'} per month on average.")
        print("  Streaming customers left more often in this comparison. Their higher")
        print("  bills could contribute, but the data cannot tell us how much of the")
        print("  churn difference came from the bill versus the add-ons themselves.")
        print("  Customer choices and other unmeasured differences may explain part of either")
        print("  result, so these records cannot establish what a price change or offer would do.")
    else:
        print("  There were too few comparable internet customers to estimate the difference.")

    print("\nComparisons match on contract, billing and payment method, and time with")
    print("the provider (0–3, 4–12, 13–24, 25–48, or 49+ months). The streaming")
    print("comparison also matches on all other services and gives more weight to")
    print("groups with more customers in both streaming categories.")


if __name__ == "__main__":
    main()
