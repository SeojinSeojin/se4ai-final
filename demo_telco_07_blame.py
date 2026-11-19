"""Compare churn and monthly bills within groups of similar telco customers."""

from collections import defaultdict
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
SERVICES = (
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
)
STREAMING = ("streamingTV", "streamingMovies")


def compare(groups, exposure):
    """Average within-group differences, giving more weight to balanced groups."""
    weight_sum = churn_a = churn_b = bill_gap = customers = strata = 0
    for rows in groups.values():
        split = exposure(rows)
        sides = [ezr.Num(), ezr.Num()]
        bills = [ezr.Num(), ezr.Num()]
        for row, side in zip(rows, split):
            if side is not None:
                bill, churn, _ = row
                ezr.add(sides[side], churn)
                ezr.add(bills[side], bill)
        a, b = (side.n for side in sides)
        if not a or not b:
            continue
        weight = a * b / (a + b)
        weight_sum += weight
        churn_a += weight * ezr.mid(sides[0])
        churn_b += weight * ezr.mid(sides[1])
        bill_gap += weight * (ezr.mid(bills[1]) - ezr.mid(bills[0]))
        customers += a + b
        strata += 1
    if not weight_sum:
        return None
    return (churn_a / weight_sum, churn_b / weight_sum,
            bill_gap / weight_sum, customers, strata)


def price_sides(rows):
    midpoint = median(row[0] for row in rows)
    # Bills at the median belong to neither side of the price contrast.
    return (None if bill == midpoint else bill > midpoint for bill, _, _ in rows)


def streaming_sides(rows):
    return (streaming for _, _, streaming in rows)


def report(result, first, second, eligible):
    if result is None:
        print("  There were no comparable groups with customers on both sides.")
        return
    a, b, dollars, n, groups = result
    print(f"  Churn was {a:.1%} for {first} and {b:.1%} for {second}")
    print(f"  ({100 * (b - a):+.1f} percentage points, "
          f"with a {dollars:+.2f} dollar difference in monthly bills).")
    print(f"  Compared {n:,} of {eligible:,} eligible customers across "
          f"{groups:,} groups.")


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    columns = {name.rstrip("+-"): i for i, name in enumerate(header)
               if not name.endswith("X")}
    price_groups = defaultdict(list)
    streaming_groups = defaultdict(list)
    same_bill_groups = defaultdict(list)
    eligible_price = eligible_streaming = 0

    for row in source:
        services = tuple(row[columns[name]] for name in SERVICES)
        streams = tuple(row[columns[name]] for name in STREAMING)
        contract, tenure, bill, churn = (
            row[columns[name]]
            for name in ("contract", "tenure", "MonthlyCharges", "churn")
        )
        if "?" in (*services, *streams, contract, tenure, bill) or churn not in ("Yes", "No"):
            continue
        base = (*services, contract, tenure // 6)
        streaming = "Yes" in streams
        observation = (bill, churn == "Yes", streaming)
        price_groups[(*base, *streams)].append(observation)
        eligible_price += 1
        if services[SERVICES.index("internetService")] in ("DSL", "Fiber_optic"):
            streaming_groups[base].append(observation)
            same_bill_groups[(*base, bill // 5)].append(observation)
            eligible_streaming += 1

    print("1. How does the monthly bill relate to churn for the same services?")
    report(compare(price_groups, price_sides),
           "customers paying less", "customers paying more", eligible_price)
    print("  The comparison uses bills below and above each group's median.")
    print()

    print("2. Is churn lower for customers with streaming add-ons?")
    print("  Comparing internet customers with neither add-on vs. TV, movies, or both:")
    report(compare(streaming_groups, streaming_sides),
           "customers without streaming", "customers with streaming", eligible_streaming)
    print("  For customers in the same $5 monthly bill range:")
    report(compare(same_bill_groups, streaming_sides),
           "customers without streaming", "customers with streaming", eligible_streaming)
    print("  The available comparisons leave streaming and higher bills linked.")
    print()
    print("Groups share the same other services, contract type, and six-month tenure range.")
    print("These are observed churn differences. The data cannot tell us how many")
    print("customers would stay if we changed a price or added streaming to their plan.")
    print("The streaming comparison cannot separate the add-on from its price.")


if __name__ == "__main__":
    main()
