"""Compare churn and monthly bills among customers with similar plans."""
from collections import defaultdict
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
BASE_SERVICES = (
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
)
STREAMING = ("streamingTV", "streamingMovies")
MIN_PER_SIDE = 5


def matched(groups):
    """Give each group weight equal to its smaller comparison arm."""
    weighted = [0.0] * 4
    weight_sum = customers = group_count = 0
    for left, right in groups:
        weight = min(len(left), len(right))
        if weight < MIN_PER_SIDE:
            continue
        group_count += 1
        customers += len(left) + len(right)
        weight_sum += weight
        for offset, arm in ((0, left), (2, right)):
            charges = ezr.adds((bill for bill, _ in arm), ezr.Num())
            weighted[offset] += weight * sum(churn for _, churn in arm) / len(arm)
            weighted[offset + 1] += weight * ezr.mid(charges)
    if weight_sum:
        return [value / weight_sum for value in weighted], customers, group_count


def report(result, low, high):
    if result is None:
        print("  Too few comparable customers to estimate a gap.")
        return
    (low_rate, low_bill, high_rate, high_bill), customers, groups = result
    gap = 100 * (high_rate - low_rate)
    print(f"  {low}: {low_rate:.1%} churn at ${low_bill:.2f}/month on average.")
    print(f"  {high}: {high_rate:.1%} churn at ${high_bill:.2f}/month on average.")
    print(f"  Difference: {gap:+.1f} percentage points in churn and "
          f"{high_bill - low_bill:+.2f} dollars/month.")
    print(f"  Based on {customers:,} customers across {groups:,} comparable groups.")


def main():
    source = ezr.csv(str(DATA))
    columns = next(source)
    required = (*BASE_SERVICES, *STREAMING, "contract", "tenure", "MonthlyCharges-", "churn")
    prices = defaultdict(list)
    streaming = defaultdict(lambda: ([], []))
    similar_bills = defaultdict(lambda: ([], []))
    for row in source:
        customer = dict(zip(columns, row))
        if any(customer[name] in ("?", "") for name in required):
            continue
        bill = customer["MonthlyCharges-"]
        churn = customer["churn"] == "Yes"
        tenure = int(customer["tenure"])
        # Separate the newest customers, whose churn can differ sharply.
        tenure_band = 0 if tenure < 6 else 1 + (tenure - 6) // 12
        base = tuple(customer[name] for name in BASE_SERVICES)
        base += (customer["contract"], tenure_band)
        addons = tuple(customer[name] for name in STREAMING)
        prices[base + addons].append((bill, churn))
        if customer["internetService"] != "No":
            has_streaming = "Yes" in addons
            streaming[base][has_streaming].append((bill, churn))
            similar_bills[base + (int(bill // 5),)][has_streaming].append((bill, churn))

    price_groups = []
    for customers in prices.values():
        typical_bill = median(bill for bill, _ in customers)
        price_groups.append((
            [(bill, churn) for bill, churn in customers if bill < typical_bill],
            [(bill, churn) for bill, churn in customers if bill > typical_bill],
        ))

    print("1. Do higher monthly charges go with more churn for the same services?")
    report(matched(price_groups), "Below the group's median bill",
           "Above the group's median bill")
    print("  Groups share the same recorded services (including streaming), contract")
    print("  term and time-with-company band. Bills exactly at the median are omitted.")

    print("\n2. Do streaming add-ons go with better retention?")
    print("  Among internet customers with the same other services, contract and tenure band:")
    report(matched(streaming.values()), "No streaming add-on",
           "At least one streaming add-on")
    print("  Comparing customers who also fall in the same $5 monthly bill band:")
    at_similar_bills = matched(similar_bills.values())
    report(at_similar_bills, "No streaming add-on", "At least one streaming add-on")
    if at_similar_bills is None:
        print("  Streaming customers paid more and left more often in the first comparison.")
        print("  There is too little overlap in bills to tell whether the extra cost")
        print("  explains the higher churn.")

    print("\nEach group needs at least five customers on each side. The rates give")
    print("more weight to groups with more customers on both sides.")
    print("These are comparisons of customer records. They cannot tell us how many")
    print("customers would stay if we cut prices or offered streaming.")


if __name__ == "__main__":
    main()
