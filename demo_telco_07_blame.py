"""Compare churn by monthly bill and streaming with similar customers."""

from collections import defaultdict
from statistics import median

import ezr
from demo_telco_01_remember import DATA
from demo_telco_05_blame import matched_gap


SERVICES = (
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
)
STREAMING = ("streamingTV", "streamingMovies")


def compare(label, groups, first, second):
    result = matched_gap(groups, first, second)
    if result is None:
        print(f"  {label} could not be compared because no groups contained both options.")
        return
    gap, count, p = result
    evidence = "clear" if p < 0.05 else "statistically inconclusive"
    print(f"  {label} had {100 * abs(gap):.1f} percentage points"
          f" {'higher' if gap >= 0 else 'lower'} churn "
          f"({count:,} comparable customers, {evidence}, p={p:.3g}).")


def main():
    source = ezr.csv(str(DATA))
    cols = {name: at for at, name in enumerate(next(source))}
    fields = (*SERVICES, "contract", "tenure", *STREAMING, "MonthlyCharges-", "churn")
    packages = defaultdict(list)
    streaming = defaultdict(lambda: defaultdict(list))
    streaming_bills = defaultdict(lambda: defaultdict(list))
    same_bill = defaultdict(lambda: defaultdict(list))
    for row in source:
        values = [row[cols[name]] for name in fields]
        if "?" in values or values[-1] not in ("Yes", "No"):
            continue
        *services, contract, tenure, tv, movies, bill, churn = values
        key = (*services, contract, (tenure - 1) // 12)
        left = churn == "Yes"
        packages[(*key, tv, movies)].append((bill, left))
        if tv in ("Yes", "No") and movies in ("Yes", "No"):
            has_streaming = "Yes" in (tv, movies)
            streaming[key][has_streaming].append(left)
            streaming_bills[key][has_streaming].append(bill)
            same_bill[(*key, bill // 5)][has_streaming].append(left)

    prices = defaultdict(lambda: defaultdict(list))
    for key, records in packages.items():
        midpoint = median(bill for bill, _ in records)
        for bill, left in records:
            if bill != midpoint:
                prices[key][bill > midpoint].append(left)

    print("Do customers with the same services leave more often at higher prices?")
    print("  Compared bills above and below the median for customers with the same")
    print("  services (including streaming), contract type, and 12-month tenure band.")
    compare("Customers paying above their group's median", prices, True, False)

    print("\nDo streaming add-ons help keep customers?")
    print("  Compared internet customers with any streaming add-on against those")
    print("  with none, matching on other services, contract type, and tenure band.")
    compare("Streaming customers", streaming, True, False)
    bill_gap = weight = 0
    for group in streaming_bills.values():
        with_addon, without_addon = group.get(True), group.get(False)
        if with_addon and without_addon:
            overlap = len(with_addon) * len(without_addon) / (len(with_addon) + len(without_addon))
            bill_gap += overlap * (sum(with_addon) / len(with_addon)
                                   - sum(without_addon) / len(without_addon))
            weight += overlap
    if weight:
        print(f"  Their monthly bills averaged ${bill_gap / weight:.2f} more in those groups.")
    print("  We also looked for matches in the same $5 monthly bill band.")
    compare("Streaming customers at similar bills", same_bill, True, False)
    print("  Each estimate uses groups where both options are observed and gives")
    print("  more weight to groups with better overlap. The same-bill comparison")
    print("  checks whether the churn gap can be separated from the higher bill.")
    print("  These records cannot establish what caused customers to leave.")


if __name__ == "__main__":
    main()
