"""Compare monthly bills and churn among customers with similar services."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
BASE_SERVICES = (
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
)
STREAMING = ("streamingTV", "streamingMovies")


def tenure_band(months):
    if months <= 6:
        return "0–6 months"
    if months <= 12:
        return "7–12 months"
    if months <= 24:
        return "13–24 months"
    if months <= 48:
        return "25–48 months"
    return "49+ months"


def load_groups():
    price_groups = defaultdict(list)
    streaming_groups = defaultdict(list)
    required = (*BASE_SERVICES, *STREAMING, "contract", "tenure",
                "MonthlyCharges-", "churn")
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if any(row[name].strip() in {"", "?"} for name in required):
                continue
            base = tuple(row[name] for name in BASE_SERVICES)
            base += (row["contract"], tenure_band(int(row["tenure"])))
            add_ons = tuple(row[name] for name in STREAMING)
            customer = (float(row["MonthlyCharges-"]), row["churn"] == "Yes")
            price_groups[base + add_ons].append(customer)
            if row["internetService"] != "No":
                streaming_groups[base].append(("Yes" in add_ons, customer))
    return price_groups, streaming_groups


def price_comparisons(groups):
    for customers in groups.values():
        middle = median(bill for bill, _ in customers)
        yield ([customer for customer in customers if customer[0] <= middle],
               [customer for customer in customers if customer[0] > middle])


def streaming_comparisons(groups):
    for customers in groups.values():
        yield ([customer for streams, customer in customers if not streams],
               [customer for streams, customer in customers if streams])


def summarize(comparisons):
    first_rate = second_rate = bill_gap = total_weight = 0.0
    count = groups = 0
    for first, second in comparisons:
        if not first or not second:
            continue
        # Give more weight to groups with more customers on both sides.
        weight = len(first) * len(second) / (len(first) + len(second))
        first_bill = sum(bill for bill, _ in first) / len(first)
        second_bill = sum(bill for bill, _ in second) / len(second)
        first_rate += weight * sum(churn for _, churn in first) / len(first)
        second_rate += weight * sum(churn for _, churn in second) / len(second)
        bill_gap += weight * (second_bill - first_bill)
        total_weight += weight
        count += len(first) + len(second)
        groups += 1
    if not groups:
        return None
    return (100 * first_rate / total_weight, 100 * second_rate / total_weight,
            bill_gap / total_weight, count, groups)


def report(title, comparison, first_label, second_label):
    print(title)
    if comparison is None:
        print("There were too few comparable customers to estimate a difference.")
        return
    first, second, bill_gap, count, groups = comparison
    gap = second - first
    print(f"Churn was {first:.1f}% {first_label} and {second:.1f}% {second_label}.")
    churn_direction = "higher" if gap >= 0 else "lower"
    bill_direction = "higher" if bill_gap >= 0 else "lower"
    print(f"The second group had churn {abs(gap):.1f} percentage points "
          f"{churn_direction} and an average monthly bill "
          f"${abs(bill_gap):.2f} {bill_direction}.")
    print(f"The comparison covers {count:,} customers across {groups:,} groups.")


def main():
    price_groups, streaming_groups = load_groups()
    print("Customer churn and monthly bills")
    print("Both comparisons group customers by phone and internet services, "
          "contract term, and time with the company. Groups with more customers "
          "on both sides carry more weight.\n")
    report("1. Do customers on the same plan churn more when they pay more?",
           summarize(price_comparisons(price_groups)),
           "at or below their group's median bill", "above it")
    print("This comparison also holds TV and movie streaming choices fixed.\n")
    report("2. Do streaming add-ons help retain customers?",
           summarize(streaming_comparisons(streaming_groups)),
           "without streaming", "with TV or movie streaming, or both")
    print("The streaming comparison includes internet customers and reflects "
          "the combined association of the add-ons and their higher bill.")
    print("\nThese records show associations. They cannot tell us how many "
          "customers a price cut would retain or isolate the effect of streaming "
          "from the cost of adding it.")


if __name__ == "__main__":
    main()
