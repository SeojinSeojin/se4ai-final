"""Compare churn within groups of customers with similar plans and account histories."""

from collections import defaultdict
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
BASE = (
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport", "contract",
)
STREAMING = ("streamingTV", "streamingMovies")
BILL_BAND = 5


def load():
    rows = ezr.csv(str(DATA))
    header = next(rows)
    columns = {
        name.removesuffix("-").removesuffix("+"): i
        for i, name in enumerate(header) if not name.endswith("X")
    }
    for row in rows:
        service = tuple(row[columns[name]] for name in BASE)
        streaming = tuple(row[columns[name]] for name in STREAMING)
        tenure = row[columns["tenure"]]
        bill = row[columns["MonthlyCharges"]]
        churn = row[columns["churn"]]
        if ("?" in service + streaming or not isinstance(tenure, (int, float))
                or not isinstance(bill, (int, float)) or churn not in ("Yes", "No")):
            continue
        # Tenure is measured in months. Keep the first six months separate.
        tenure_band = 0 if tenure <= 6 else 1 + int((tenure - 7) // 12)
        yield service + (tenure_band,), streaming, bill, int(churn == "Yes")


def price_comparison(groups):
    """Fit a common bill slope with a separate baseline for each group."""
    cross_product = bill_variation = 0.0
    customers = 0
    for group in groups.values():
        mean_bill = ezr.mid(ezr.adds(bill for bill, _ in group))
        mean_churn = ezr.mid(ezr.adds(churn for _, churn in group))
        spread = sum((bill - mean_bill) ** 2 for bill, _ in group)
        if not spread:
            continue
        customers += len(group)
        bill_variation += spread
        cross_product += sum(
            (bill - mean_bill) * (churn - mean_churn) for bill, churn in group
        )
    return (100 * BILL_BAND * cross_product / bill_variation if bill_variation else None,
            customers)


def streaming_comparison(groups):
    """Average within-group differences, weighting by overlap in group sizes."""
    churn_gap = bill_gap = total_weight = 0.0
    customers = 0
    for without, with_streaming in groups.values():
        if not without or not with_streaming:
            continue
        n0, n1 = len(without), len(with_streaming)
        weight = n0 * n1 / (n0 + n1)
        for group, sign in ((without, -1), (with_streaming, 1)):
            bill, churn = zip(*group)
            bill_gap += sign * weight * ezr.mid(ezr.adds(bill))
            churn_gap += sign * weight * ezr.mid(ezr.adds(churn))
        total_weight += weight
        customers += n0 + n1
    if not total_weight:
        return None, None, customers
    return 100 * churn_gap / total_weight, bill_gap / total_weight, customers


def churn_difference(points):
    direction = "higher" if points >= 0 else "lower"
    return f"{abs(points):.2f} percentage points {direction} churn"


def main():
    price = defaultdict(list)
    streaming = defaultdict(lambda: ([], []))
    same_bill = defaultdict(lambda: ([], []))
    customers = internet_customers = 0
    for base, add_ons, bill, churn in load():
        customers += 1
        price[base + add_ons].append((bill, churn))
        if base[2] in ("No", "No_internet_service") or not all(
            value in ("Yes", "No") for value in add_ons
        ):
            continue
        internet_customers += 1
        has_streaming = int("Yes" in add_ons)
        streaming[base][has_streaming].append((bill, churn))
        same_bill[base + (int(bill // BILL_BAND),)][has_streaming].append((bill, churn))

    print("1. How much does the monthly bill matter for the same services?")
    points, compared = price_comparison(price)
    if points is None:
        print("   There was too little bill variation to estimate a difference.")
    else:
        print(f"   A ${BILL_BAND} higher monthly bill was associated with "
              f"{churn_difference(points)}.")
        print(f"   The estimate uses {compared:,} of {customers:,} customers, comparing "
              "the same services (including streaming), contract term, and similar tenure.")

    print("\n2. Do streaming add-ons help customers stay?")
    points, dollars, compared = streaming_comparison(streaming)
    if points is None:
        print("   There were too few comparable customers to estimate a difference.")
    else:
        print(f"   Internet customers with TV or movie streaming had {churn_difference(points)} "
              f"and paid ${abs(dollars):.2f} {'more' if dollars >= 0 else 'less'} per month "
              "on average.")
        print(f"   That compares {compared:,} of {internet_customers:,} internet customers "
              "with the same other services, contract term, and similar tenure.")
    points, _, compared = streaming_comparison(same_bill)
    if points is None:
        print(f"   There was too little overlap within ${BILL_BAND} bill bands.")
    else:
        print(f"   Within the same ${BILL_BAND} monthly bill band, streaming customers had "
              f"{churn_difference(points)} ({compared:,} comparable customers).")
        print("   This comparison covers a different mix of customers, so the change in "
              "the churn gap cannot tell us how much churn the added cost caused.")
    print("\nThese are estimates from customer records. They cannot establish how many "
          "customers would stay if John lowered prices or offered streaming.")


if __name__ == "__main__":
    main()
