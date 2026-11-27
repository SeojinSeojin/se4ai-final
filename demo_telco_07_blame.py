"""Compare churn and monthly bills among customers with similar accounts."""

from collections import defaultdict
from statistics import mean

from demo_telco_01_remember import DATA, SERVICES, group_value, load_customers
from demo_telco_02_remember import MONTHLY

STREAMING = ("streamingTV", "streamingMovies")
OTHER_SERVICES = tuple(field for field in SERVICES if field not in STREAMING)


def groups_by_account(customers, services):
    groups = defaultdict(list)
    for row in customers:
        key = (*[row[field] for field in services], row["contract"],
               group_value(row, "tenure"), row["paymentMethod"])
        groups[key].append(row)
    return groups.values()


def price_slope(customers):
    """Estimate churn change per dollar using only within-group variation."""
    cross_product = price_variation = 0.0
    covered = 0
    for group in groups_by_account(customers, SERVICES):
        bills = [row[MONTHLY] for row in group]
        if min(bills) == max(bills):
            continue
        bill_mean = mean(bills)
        # Centering bills makes the churn mean cancel from the cross-product.
        cross_product += sum(bill - bill_mean for bill, row in zip(bills, group)
                             if row["churn"] == "Yes")
        price_variation += sum((bill - bill_mean) ** 2 for bill in bills)
        covered += len(group)
    return (cross_product / price_variation if price_variation else None), covered


def compare_streaming(customers):
    covered = 0
    without_churn = with_churn = bill_gap = 0.0
    for group in groups_by_account(customers, OTHER_SERVICES):
        without, with_addons = [], []
        for row in group:
            has_streaming = any(row[field] == "Yes" for field in STREAMING)
            (with_addons if has_streaming else without).append(row)
        if not without or not with_addons:
            continue
        weight = len(group)
        covered += weight
        without_churn += weight * mean(row["churn"] == "Yes" for row in without)
        with_churn += weight * mean(row["churn"] == "Yes" for row in with_addons)
        bill_gap += weight * (mean(row[MONTHLY] for row in with_addons)
                              - mean(row[MONTHLY] for row in without))
    if covered:
        return without_churn / covered, with_churn / covered, bill_gap / covered, covered
    return None


def main():
    fields = (*SERVICES, "contract", "tenure", "paymentMethod", MONTHLY)
    customers = [row for row in load_customers(DATA)
                 if row["churn"] in {"Yes", "No"}
                 and all(row[field] is not None for field in fields)]
    slope, covered = price_slope(customers)

    print("1. How much does the monthly bill matter for customers with the same services?")
    print("  We compare accounts with identical services, the same contract and payment")
    print("  method, and similar time as a customer (first year, second year, or longer).")
    if slope is None:
        print("  Comparable accounts had too little price variation for an estimate.")
    else:
        print(f"  A $5 higher monthly bill was associated with a {500 * slope:+.2f}")
        print(f"  percentage-point change in churn ({covered:,} comparable accounts).")

    print("\n2. Do streaming add-ons help keep customers once the higher bill is included?")
    internet = [row for row in customers if row["internetService"] in {"DSL", "Fiber_optic"}]
    comparison = compare_streaming(internet)
    if comparison:
        without, with_addons, bill_gap, covered = comparison
        gap = with_addons - without
        print(f"  Among {covered:,} internet accounts matched on their other services and")
        print(f"  account details, churn was {with_addons:.1%} with streaming TV, movies,")
        print(f"  or both, and {without:.1%} with neither ({100 * gap:+.2f} percentage points).")
        direction = "higher" if bill_gap >= 0 else "lower"
        print(f"  The monthly bill was ${abs(bill_gap):.2f} {direction} on average with streaming.")
        internet_slope, _ = price_slope(internet)
        if internet_slope is not None:
            price_gap = bill_gap * internet_slope
            print(f"  The estimated bill contribution is {100 * price_gap:+.2f} percentage")
            print(f"  points of churn. At the same bill, the estimated streaming gap is")
            print(f"  {100 * (gap - price_gap):+.2f} percentage points, assuming a constant price")
            print("  relationship among internet accounts.")
            if gap > 0 and price_gap <= 0:
                print("  Streaming customers left more often, and the higher bill")
                print("  does not explain the difference in this analysis.")
    else:
        print("  Too few comparable internet accounts to estimate a streaming difference.")
    print("  These are patterns in past accounts. A trial would measure what happens")
    print("  when customers are offered a different price or streaming package.")


if __name__ == "__main__":
    main()
