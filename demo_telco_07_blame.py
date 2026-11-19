"""Compare churn and monthly bills among customers with similar plans."""

from collections import defaultdict
from math import fsum
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
BASE_SERVICES = (
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
)
STREAMING = ("streamingTV", "streamingMovies")


def summarize(groups):
    """Compare two groups using the same mix of plans on both sides."""
    comparisons = []
    customers = 0
    for lower, upper in groups:
        if not lower or not upper:
            continue
        n_lower, n_upper = len(lower), len(upper)
        customers += n_lower + n_upper
        weight = n_lower * n_upper / (n_lower + n_upper)
        comparisons.append((
            weight,
            fsum(churn for _, churn in lower) / n_lower,
            fsum(churn for _, churn in upper) / n_upper,
            fsum(price for price, _ in upper) / n_upper
            - fsum(price for price, _ in lower) / n_lower,
        ))

    if not comparisons:
        return None
    total_weight = fsum(weight for weight, *_ in comparisons)
    low, high, price_gap = (
        fsum(row[0] * row[column] for row in comparisons) / total_weight
        for column in (1, 2, 3)
    )
    return low, high, price_gap, customers


def price_groups(plans):
    for observations in plans.values():
        prices = sorted(price for price, _ in observations)
        middle = len(prices) // 2
        cutoff = (prices[(len(prices) - 1) // 2] + prices[middle]) / 2
        yield (
            [row for row in observations if row[0] < cutoff],
            [row for row in observations if row[0] > cutoff],
        )


def report(result, first, second):
    if result is None:
        print("There were too few comparable customers to estimate a difference.")
        return
    low, high, price_gap, customers = result
    change = 100 * (high - low)
    print(f"Churn was {low:.1%} for {first} and {high:.1%} for {second}.")
    print(f"The difference was {change:+.1f} percentage points "
          f"and the monthly bill difference was ${price_gap:+.2f}.")
    print(f"The comparison used {customers:,} customers.")


def main():
    rows = iter(ezr.csv(str(DATA)))
    columns = {name: index for index, name in enumerate(next(rows))
               if not name.endswith("X")}
    match_columns = tuple(columns[name] for name in (*BASE_SERVICES, "contract"))
    stream_columns = tuple(columns[name] for name in STREAMING)
    price_plans = defaultdict(list)
    streaming_plans = defaultdict(lambda: ([], []))

    for row in rows:
        price = row[columns["MonthlyCharges-"]]
        churn = row[columns["churn"]]
        tenure = row[columns["tenure"]]
        plan = tuple(row[index] for index in match_columns)
        streaming = tuple(row[index] for index in stream_columns)
        if ("?" in (*plan, *streaming) or churn not in ("Yes", "No")
                or not isinstance(price, (int, float))
                or not isinstance(tenure, (int, float))):
            continue

        # Compare customers at similar points in their subscription.
        plan += (sum(tenure >= month for month in (6, 12, 24, 48)),)
        observation = (price, churn == "Yes")
        price_plans[plan + streaming].append(observation)
        if all(value in ("Yes", "No") for value in streaming):
            streaming_plans[plan]["Yes" in streaming].append(observation)

    print("1. Do higher monthly bills go with more churn on the same services?")
    report(summarize(price_groups(price_plans)),
           "customers with lower bills", "customers with higher bills")
    print("This compares bills below and above the middle bill within each "
          "group with the same services, contract type, and similar tenure.")

    print("\n2. Do customers with streaming add-ons stay more often?")
    report(summarize(streaming_plans.values()),
           "internet customers without streaming",
           "internet customers with one or both streaming add-ons")
    print("This compares customers with the same other services, contract type, "
          "and similar tenure. It measures streaming and its bill difference "
          "together, so it cannot tell how much each contributed to churn.")
    print("\nThese comparisons describe past customers. They cannot predict "
          "how many customers a price cut or streaming offer would retain.")


if __name__ == "__main__":
    main()
