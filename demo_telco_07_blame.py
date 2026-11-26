"""Compare churn by monthly bill and streaming among similar telco customers."""

from collections import defaultdict
from statistics import mean, median

from demo_marketing_01_remember import read_moot
from demo_telco_01_remember import DATA, SERVICES

BILL = "MonthlyCharges-"
STREAMING = ("streamingTV", "streamingMovies")
OTHER_SERVICES = tuple(field for field in SERVICES if field not in STREAMING)


def peers(rows, services, same_bill=False):
    groups = defaultdict(list)
    for row in rows:
        key = (*(row[field] for field in services), row["contract"], int(row["tenure"]) // 12)
        if same_bill:
            key += (row[BILL] // 5,)
        groups[key].append(row)
    return groups.values()


def compare(groups, split, labels, eligible):
    """Give each group with both options weight proportional to its size."""
    covered = 0
    bill_gap = 0.0
    rates = [0.0, 0.0]
    for group in groups:
        left, right = split(group)
        if not left or not right:
            continue
        weight = len(left) + len(right)
        covered += weight
        bill_gap += weight * (mean(row[BILL] for row in right) -
                               mean(row[BILL] for row in left))
        for i, option in enumerate((left, right)):
            rates[i] += weight * mean(row["churn"] == "Yes" for row in option)
    if not covered:
        print("  No comparable groups had both options.")
        return
    low, high = (rate / covered for rate in rates)
    print(f"  {labels[0]} {low:.1%} left | {labels[1]} {high:.1%} left "
          f"({100 * (high - low):+.1f} percentage points)")
    print(f"  Average monthly bill difference ({labels[1]} minus {labels[0]}) "
          f"${bill_gap / covered:.2f}. Compared {covered:,} of {eligible:,} eligible customers.")


def price_split(group):
    midpoint = median(row[BILL] for row in group)
    return ([row for row in group if row[BILL] < midpoint],
            [row for row in group if row[BILL] > midpoint])


def streaming_split(group):
    return ([row for row in group if all(row[field] == "No" for field in STREAMING)],
            [row for row in group if any(row[field] == "Yes" for field in STREAMING)])


def main():
    rows = [row for _, row in read_moot(DATA)
            if row["churn"] in ("No", "Yes")
            and all(row[field] is not None for field in (*SERVICES, BILL, "contract", "tenure"))]
    print("Do customers with higher monthly bills leave more often for the same services?")
    print("Compare bills below and above the median among customers with the exact same")
    print("services and contract type, grouped by years as a customer. Median ties are omitted.")
    compare(peers(rows, SERVICES), price_split, ("Lower bill", "Higher bill"), len(rows))

    internet = [row for row in rows if all(row[field] in ("No", "Yes") for field in STREAMING)]
    labels = ("No streaming", "TV or movie streaming")
    print("\nDo streaming add-ons improve retention, and how does the bill factor in?")
    print("Among internet customers with the same other services, contract and tenure band,")
    print("first compare streaming customers at the monthly bills they actually paid.")
    compare(peers(internet, OTHER_SERVICES), streaming_split, labels, len(internet))
    print("Then also require bills to fall in the same $5 range.")
    compare(peers(internet, OTHER_SERVICES, same_bill=True), streaming_split, labels, len(internet))
    print("The streaming comparison combines the add-on and the higher bill. With no")
    print("comparable customers in the same price range, we cannot tell how much each contributed.")
    print("These are comparisons in a customer snapshot. They cannot establish whether")
    print("changing someone's bill or adding streaming would change their decision to leave.")


if __name__ == "__main__":
    main()
