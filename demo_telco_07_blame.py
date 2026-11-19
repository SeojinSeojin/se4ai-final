"""Compare churn within service bundles and contract terms."""
from collections import defaultdict
from pathlib import Path
from statistics import mean

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
SERVICES = (
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
)
STREAMING = ("streamingTV", "streamingMovies")


def price_slope(groups):
    """Estimate the churn-rate change per dollar from variation within groups."""
    covariance = variation = 0.0
    customers = 0
    for group in groups:
        prices, churn = zip(*group)
        if min(prices) == max(prices):
            continue
        customers += len(group)
        average_price, average_churn = mean(prices), mean(churn)
        for price, outcome in group:
            covariance += (price - average_price) * (outcome - average_churn)
            variation += (price - average_price) ** 2
    return covariance / variation, customers


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    names = (*SERVICES, "contract", *STREAMING, "MonthlyCharges-", "churn")
    positions = [table.names.index(name) for name in names]
    bundles = defaultdict(list)
    streaming = defaultdict(lambda: ([], []))

    for row in table.rows:
        *bundle, tv, movies, price, churn = (row[pos] for pos in positions)
        if "?" in (*bundle, tv, movies) or type(price) not in (int, float):
            continue
        if churn not in ("Yes", "No"):
            continue
        observation = (price, int(churn == "Yes"))
        key = tuple(bundle)
        bundles[(*key, tv, movies)].append(observation)
        if tv in ("Yes", "No") and movies in ("Yes", "No"):
            streaming[key][int("Yes" in (tv, movies))].append(observation)

    slope, customers = price_slope(bundles.values())
    print("1. Does a higher monthly bill affect churn for the same services?")
    print(f"   A $5 higher monthly bill was associated with {abs(500 * slope):.2f}"
          f" percentage points {'less' if slope < 0 else 'more'} churn.")
    print(f"   This compares {customers:,} customers in groups with identical services,"
          " streaming choices and contract terms, where bills varied.")

    comparable = {key: pair for key, pair in streaming.items() if all(pair)}
    weighted = [0.0, 0.0, 0.0]
    total_weight = 0.0
    count = 0
    for without, with_streaming in comparable.values():
        # Give more weight to groups with enough customers on both sides.
        weight = len(without) * len(with_streaming) / (len(without) + len(with_streaming))
        price_without, churn_without = map(mean, zip(*without))
        price_with, churn_with = map(mean, zip(*with_streaming))
        weighted[0] += weight * (price_with - price_without)
        weighted[1] += weight * churn_without
        weighted[2] += weight * churn_with
        total_weight += weight
        count += len(without) + len(with_streaming)

    bill_gap, churn_without, churn_with = (value / total_weight for value in weighted)
    # Re-estimate the price slope in the comparison sample, holding streaming
    # choices fixed so the price estimate does not mix one and two add-ons.
    streaming_slope, _ = price_slope(
        group for key, group in bundles.items()
        if key[:-2] in comparable and all(choice in ("Yes", "No") for choice in key[-2:])
    )
    churn_gap = churn_with - churn_without
    bill_association = bill_gap * streaming_slope
    adjusted_gap = churn_gap - bill_association

    print("\n2. Do streaming add-ons help retention after accounting for the bill?")
    print(f"   Among {count:,} internet customers with comparable other services"
          " and contract terms,")
    print(f"   churn was {churn_with:.1%} with TV or movie streaming versus"
          f" {churn_without:.1%} without either,")
    print(f"   a {100 * churn_gap:+.2f} percentage-point difference."
          f" Streaming customers paid ${bill_gap:.2f} more per month on average.")
    print("   Applying the price relationship estimated within these groups, the"
          f" bill gap corresponds to {100 * bill_association:+.2f} percentage points.")
    print(f"   At the same modeled bill, the streaming difference is"
          f" {100 * adjusted_gap:+.2f} percentage points.")
    if churn_gap > 0 and adjusted_gap > 0:
        print("   Streaming customers churned more often, even after adjusting for the bill.")
    print("\nThese are historical associations. The bill adjustment assumes a common")
    print("price relationship across groups. The data cannot tell us how many")
    print("cancellations a discount or a streaming offer would prevent.")


if __name__ == "__main__":
    main()
