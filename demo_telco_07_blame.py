"""Compare churn and monthly bills within comparable customer groups."""

from collections import defaultdict
from statistics import mean, median

from demo_telco_01_remember import DATA, SERVICES, read_customers, tenure_band
from demo_telco_05_blame import CHURN
from demo_telco_06_blame import BILL

STREAMING = ("streamingTV", "streamingMovies")
BUNDLE = ("internetService", *SERVICES)
NON_STREAMING = tuple(name for name in BUNDLE if name not in STREAMING)


def compare(groups, split):
    """Average both groups' outcomes using the same mix of comparable customers."""
    totals = [0.0] * 4
    matched = 0
    for rows in groups.values():
        lower, higher = [], []
        for row, flag in zip(rows, split(rows)):
            (higher if flag else lower).append(row)
        if not lower or not higher:
            continue
        weight = len(rows)
        matched += weight
        values = [mean(row[CHURN] == "Yes" for row in side) for side in (lower, higher)]
        values += [mean(row[BILL] for row in side) for side in (lower, higher)]
        for i, value in enumerate(values):
            totals[i] += weight * value
    if matched:
        return matched, [total / matched for total in totals]
    return 0, []


def show(groups, split, labels, eligible):
    matched, values = compare(groups, split)
    print(f"  {matched:,} of {eligible:,} eligible customers were in groups with both options.")
    if not matched:
        return False
    a, b, bill_a, bill_b = values
    print(f"  {labels[0]} averaged ${bill_a:.2f}/month with {a:.1%} churn.")
    print(f"  {labels[1]} averaged ${bill_b:.2f}/month with {b:.1%} churn.")
    print(f"  Difference for the second group: ${bill_b - bill_a:+.2f}/month and "
          f"{100 * (b - a):+.1f} percentage points of churn (using unrounded rates).")
    return True


def above_median(rows):
    midpoint = median(row[BILL] for row in rows)
    return (row[BILL] > midpoint for row in rows)


def has_streaming(rows):
    return (any(row[name] == "Yes" for name in STREAMING) for row in rows)


def main():
    prices, streaming, similar_bills = defaultdict(list), defaultdict(list), defaultdict(list)
    eligible = internet = 0
    for _, row in read_customers(DATA):
        if row[CHURN] not in ("Yes", "No") or any(
            row[name] is None for name in (*BUNDLE, BILL, "contract", "tenure")
        ):
            continue
        eligible += 1
        contract_tenure = row["contract"], tenure_band(row["tenure"])
        prices[contract_tenure + tuple(row[name] for name in BUNDLE)].append(row)
        if row["internetService"] in ("DSL", "Fiber_optic"):
            internet += 1
            key = contract_tenure + tuple(row[name] for name in NON_STREAMING)
            streaming[key].append(row)
            similar_bills[key + (int(row[BILL] // 5),)].append(row)

    print("1. How much does the monthly bill matter for customers with the same services?")
    print("  Within each exact service bundle, contract type and tenure band, we compare "
          "bills above the median with bills at or below it.")
    show(prices, above_median, ("Lower-bill customers", "Higher-bill customers"), eligible)

    print("\n2. Do streaming add-ons improve retention enough to offset the higher bill?")
    print("  Among internet customers with the same other services, contract type and "
          "tenure band, we compare no streaming with TV, movies or both.")
    labels = "Customers without streaming", "Customers with streaming"
    show(streaming, has_streaming, labels, internet)
    print("  We also compare customers within the same $5 monthly bill range.")
    if not show(similar_bills, has_streaming, labels, internet):
        print("  With no overlap at similar bills in these groups, we cannot tell "
              "whether the higher bill explains the extra churn.")
    print("  These comparisons describe observed churn. A price change or streaming "
          "offer would need testing to establish its effect.")


if __name__ == "__main__":
    main()
