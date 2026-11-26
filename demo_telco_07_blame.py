"""Compare observed churn within groups of customers on similar plans."""

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
SERVICES = (
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
)
STREAMING = ("streamingTV", "streamingMovies")
MIN_PER_SIDE = 3


@dataclass(frozen=True)
class Customer:
    plan: tuple
    streaming: tuple
    has_internet: bool
    monthly_bill: float
    churned: bool


def load_customers():
    required = SERVICES + STREAMING + ("contract", "tenure", "MonthlyCharges-", "churn")
    customers = []
    skipped = 0
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            values = {name: row[name].strip() for name in required}
            if any(value in ("", "?") for value in values.values()):
                skipped += 1
                continue
            # Tenure is measured in months in this file, despite its lowercase header.
            tenure = int(values["tenure"])
            tenure_band = sum(tenure >= start for start in (6, 12, 24, 48))
            plan = tuple(values[name] for name in SERVICES) + (values["contract"], tenure_band)
            customers.append(Customer(
                plan=plan,
                streaming=tuple(values[name] for name in STREAMING),
                has_internet=values["internetService"] != "No",
                monthly_bill=float(values["MonthlyCharges-"]),
                churned=values["churn"] == "Yes",
            ))
    return customers, skipped


def compare(customers, group_key, cutoff):
    groups = defaultdict(list)
    for customer in customers:
        groups[group_key(customer)].append(customer)

    weighted_rates = [0.0, 0.0]
    weighted_bills = [0.0, 0.0]
    weight_total = customer_count = group_count = 0
    for group in groups.values():
        is_high = cutoff(group)
        sides = ([], [])
        for customer in group:
            sides[is_high(customer)].append(customer)

        # Use the same mix of plans on both sides, with weight set by
        # the smaller side so heavily imbalanced groups have less influence.
        weight = min(map(len, sides))
        if weight < MIN_PER_SIDE:
            continue
        for index, side in enumerate(sides):
            weighted_rates[index] += weight * mean(c.churned for c in side)
            weighted_bills[index] += weight * mean(c.monthly_bill for c in side)
        weight_total += weight
        customer_count += len(group)
        group_count += 1

    if not weight_total:
        return None
    return (
        [rate / weight_total for rate in weighted_rates],
        [bill / weight_total for bill in weighted_bills],
        customer_count,
        group_count,
    )


def higher_bill(group):
    middle = median(c.monthly_bill for c in group)
    return lambda customer: customer.monthly_bill > middle


def has_streaming(_group):
    return lambda customer: "Yes" in customer.streaming


def count_similar_bills(customers, tolerance):
    plans = defaultdict(lambda: ([], []))
    for customer in customers:
        plans[customer.plan]["Yes" in customer.streaming].append(customer.monthly_bill)

    count = 0
    for without_streaming, with_streaming in plans.values():
        for bills, counterparts in (
            (without_streaming, with_streaming),
            (with_streaming, without_streaming),
        ):
            count += sum(
                any(abs(bill - other) <= tolerance for other in counterparts)
                for bill in bills
            )
    return count


def describe(result, first_label, second_label, eligible):
    if result is None:
        print("Too few comparable customers to estimate a difference.")
        return
    rates, bills, customers, groups = result
    gap = 100 * (rates[1] - rates[0])
    direction = f"{abs(gap):.1f} percentage points {'higher' if gap > 0 else 'lower'}"
    if abs(gap) < 0.05:
        direction = "essentially the same"
    print(f"  {first_label}: {rates[0]:.1%} churn, ${bills[0]:.2f}/month on average")
    print(f"  {second_label}: {rates[1]:.1%} churn, ${bills[1]:.2f}/month on average")
    print(f"  Churn for the second group was {direction}.")
    print(f"  Comparison covers {customers:,} of {eligible:,} eligible customers "
          f"across {groups:,} comparable groups.")


def main():
    customers, skipped = load_customers()
    internet = [c for c in customers if c.has_internet]
    print(f"Customer churn from {len(customers):,} usable records "
          f"({skipped:,} skipped for missing fields).")
    print("Comparisons account for contract, time as a customer, and services as described below.")
    print("Time bands are 0–5, 6–11, 12–23, 24–47, and 48+ months.")
    print("Churn rates use the same mix of plans on both sides, with at least "
          "three customers per side in each group.")

    print("\n1. Do customers paying more for the same services leave more often?")
    print("   Compare bills above the median with bills at or below it within each "
          "service bundle, including streaming.")
    price = compare(customers, lambda c: c.plan + c.streaming, higher_bill)
    describe(price, "Lower monthly bill", "Higher monthly bill", len(customers))

    print("\n2. Do streaming add-ons help retention, and what about the bill?")
    print("   Among internet customers with the same other services:")
    streaming = compare(internet, lambda c: c.plan, has_streaming)
    describe(streaming, "No streaming", "TV, movies, or both", len(internet))

    near_bills = count_similar_bills(internet, tolerance=5)
    print(f"   Only {near_bills:,} of {len(internet):,} internet customers had a "
          "counterpart with the same other services, contract, and tenure band "
          "who differed in streaming status and paid within $5 a month.")
    print("   That leaves too little overlap to tell whether the higher streaming bill "
          "drove customers away or whether other differences explain the churn gap.")

    print("\nThese comparisons show what happened in the records. "
          "A small randomized test of a streaming offer with and without a bill "
          "increase could check whether price changes retention before a wider rollout.")


if __name__ == "__main__":
    main()
