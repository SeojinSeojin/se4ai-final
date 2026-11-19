"""Compare churn and monthly charges within groups of similar telco customers."""

from collections import defaultdict
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
BASE_PLAN = (
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport", "contract",
)
STREAMING = ("streamingTV", "streamingMovies")


def group_customers(customers, fields):
    groups = defaultdict(list)
    for customer in customers:
        values = tuple(customer[field] for field in fields)
        if "?" in values:
            continue
        # Match customers in their first year more closely.
        tenure = customer["tenure"]
        tenure_band = (tenure - 1) // (3 if tenure <= 12 else 12)
        groups[values + (tenure <= 12, tenure_band)].append(customer)
    return groups.values()


def compare(groups, split):
    """Standardize both sides to the same mix of comparable groups."""
    total_weight = 0
    counts = [0, 0]
    rates = [0.0, 0.0]
    price_gap = 0.0
    for group in groups:
        lower, upper = split(group)
        if not lower or not upper:
            continue
        # Groups with many customers on both sides contribute the most.
        weight = len(lower) * len(upper) / len(group)
        total_weight += weight
        prices = []
        for index, side in enumerate((lower, upper)):
            counts[index] += len(side)
            churn = ezr.adds((row["churn"] for row in side), ezr.Sym())
            rates[index] += weight * churn.has.get("Yes", 0) / churn.n
            price = ezr.adds((row["MonthlyCharges-"] for row in side), ezr.Num())
            prices.append(ezr.mid(price))
        price_gap += weight * (prices[1] - prices[0])
    if not total_weight:
        return None
    return rates[0] / total_weight, rates[1] / total_weight, price_gap / total_weight, counts


def split_price(group):
    cutoff = median(row["MonthlyCharges-"] for row in group)
    return (
        [row for row in group if row["MonthlyCharges-"] <= cutoff],
        [row for row in group if row["MonthlyCharges-"] > cutoff],
    )


def split_streaming(group):
    return (
        [row for row in group if all(row[field] == "No" for field in STREAMING)],
        [row for row in group if any(row[field] == "Yes" for field in STREAMING)],
    )


def report(result, lower_label, upper_label):
    if result is None:
        print("There were too few comparable customers to estimate a difference.")
        return
    lower_rate, upper_rate, price_gap, (lower_count, upper_count) = result
    gap = 100 * (upper_rate - lower_rate)
    print(f"  {lower_label}: {lower_rate:.1%} churn ({lower_count:,} customers)")
    print(f"  {upper_label}: {upper_rate:.1%} churn ({upper_count:,} customers)")
    print(f"  Difference for {upper_label.lower()}: {gap:+.1f} percentage points "
          f"in churn and {price_gap:+.2f} dollars on the monthly bill.")


def main():
    rows = ezr.csv(str(DATA))
    names = next(rows)
    customers = []
    for row in rows:
        customer = dict(zip(names, row))
        if (customer["churn"] in ("Yes", "No")
                and isinstance(customer["MonthlyCharges-"], (float, int))
                and isinstance(customer["tenure"], int)):
            customers.append(customer)

    print("1. Do customers who pay more for the same services leave more often?")
    print("  This compares bills above the group median with bills at or below it")
    print("  for customers with the same services and contract and similar tenure.")
    price_result = compare(group_customers(customers, BASE_PLAN + STREAMING), split_price)
    report(price_result, "Lower monthly bills", "Higher monthly bills")

    print()
    print("2. Do streaming add-ons help keep customers?")
    eligible = [
        row for row in customers
        if row["internetService"] not in ("No", "?")
        and all(row[field] in ("Yes", "No") for field in STREAMING)
    ]
    print("  This compares internet customers with either streaming add-on or both")
    print("  with those who have neither, matching on other services, contract, and tenure.")
    streaming_result = compare(group_customers(eligible, BASE_PLAN), split_streaming)
    report(streaming_result, "No streaming add-ons", "Streaming add-ons")
    if streaming_result is not None:
        without, with_streaming, price_gap, _ = streaming_result
        direction = "less often" if with_streaming < without else "more often"
        if with_streaming == without:
            direction = "at the same rate"
        bill = "higher" if price_gap > 0 else "lower" if price_gap < 0 else "unchanged"
        print(f"  Streaming customers left {direction} overall, and their bills were {bill}.")

    print()
    print("These comparisons use groups with customers on both sides and give more")
    print("weight to groups with more comparable customers. The records show associations.")
    print("They cannot tell us how much churn a price cut would prevent or separate")
    print("the effect of streaming from the effect of the bill that comes with it.")


if __name__ == "__main__":
    main()
