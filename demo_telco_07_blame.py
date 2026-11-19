"""Compare observed churn among Telco customers with similar plans."""

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, quantiles


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
BASE_SERVICES = (
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
)
STREAMING = ("streamingTV", "streamingMovies")
PRICE = "MonthlyCharges-"
REQUIRED = (*BASE_SERVICES, *STREAMING, "contract", "tenure", PRICE, "churn")


@dataclass(frozen=True)
class Customer:
    plan: tuple
    streaming: tuple
    price: float
    churned: bool


def load_customers():
    customers = []
    skipped = 0
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            if any(row[name].strip() in {"", "?"} for name in REQUIRED):
                skipped += 1
                continue
            # Tenure is recorded in months despite its lowercase MOOT header.
            tenure_months = int(row["tenure"])
            tenure_band = sum(tenure_months >= cut for cut in (6, 12, 24, 48))
            plan = tuple(row[name] for name in BASE_SERVICES)
            plan += (row["contract"], tenure_band)
            customers.append(Customer(
                plan, tuple(row[name] for name in STREAMING),
                float(row[PRICE]), row["churn"] == "Yes",
            ))
    return customers, skipped


def group_by(customers, key):
    groups = defaultdict(list)
    for customer in customers:
        groups[key(customer)].append(customer)
    return groups.values()


def cheaper_and_dearer(group):
    if len(group) < 3:
        return [], []
    low, high = quantiles([c.price for c in group], n=3, method="inclusive")
    if low == high:
        return [], []
    return [c for c in group if c.price <= low], [c for c in group if c.price >= high]


def without_and_with_streaming(group):
    return (
        [c for c in group if c.streaming == ("No", "No")],
        [c for c in group if "Yes" in c.streaming],
    )


def report(groups, split, labels):
    """Average both groups' rates using the same weights across comparisons."""
    weights = []
    rates = [[], []]
    price_gaps = []
    counts = [0, 0]
    for group in groups:
        first, second = split(group)
        if not first or not second:
            continue
        # Downweight groups where one side of the comparison is scarce.
        weights.append(len(first) * len(second) / (len(first) + len(second)))
        for index, side in enumerate((first, second)):
            rates[index].append(mean(c.churned for c in side))
            counts[index] += len(side)
        price_gaps.append(mean(c.price for c in second) - mean(c.price for c in first))

    if not weights:
        print("  There were no comparable customers on both sides.")
        return

    def weighted_average(values):
        return sum(weight * value for weight, value in zip(weights, values)) / sum(weights)

    first_rate, second_rate = (100 * weighted_average(side) for side in rates)
    print(f"  {labels[0]}: {first_rate:.1f}% churn. {labels[1]}: {second_rate:.1f}% churn.")
    print(f"  Difference: {second_rate - first_rate:+.1f} percentage points in churn "
          f"and {weighted_average(price_gaps):+.2f} dollars per month.")
    print(f"  Compared {counts[0]:,} and {counts[1]:,} customers across "
          f"{len(weights):,} groups with customers on both sides.")


def main():
    customers, skipped = load_customers()
    internet_customers = [
        c for c in customers if all(value in {"Yes", "No"} for value in c.streaming)
    ]
    print(f"Telco churn | {len(customers):,} customers with complete inputs "
          f"({skipped:,} skipped)")
    print("Comparisons hold contract and service choices fixed, with customers grouped "
          "by time with the company (0–5, 6–11, 12–23, 24–47, or 48+ months).")

    print("\n1. How much does the monthly bill matter for the same services?")
    print("  Comparing the lowest and highest thirds of monthly bills within each "
          "group, including the same TV and movie add-ons. "
          "This measures the churn difference at the price gaps observed here.")
    report(group_by(customers, lambda c: (c.plan, c.streaming)), cheaper_and_dearer,
           ("Lower bills", "Higher bills"))

    print("\n2. Do streaming add-ons help retention once the bill is considered?")
    print(f"  Among {len(internet_customers):,} internet customers, we compare those "
          "with either or both streaming add-ons with those who have neither, "
          "holding the other services fixed.")
    report(group_by(internet_customers, lambda c: c.plan), without_and_with_streaming,
           ("No streaming", "Has streaming"))
    print("  Comparing again within the same $5 monthly bill bands, where both "
          "streaming choices are represented.")
    report(group_by(internet_customers, lambda c: (c.plan, int(c.price // 5))),
           without_and_with_streaming, ("No streaming", "Has streaming"))
    print("  Where prices overlap, the same-price comparison covers only those customers. "
          "The overall comparison combines streaming with its higher bill. "
          "It cannot tell us how much each contributed to churn.")


if __name__ == "__main__":
    main()
