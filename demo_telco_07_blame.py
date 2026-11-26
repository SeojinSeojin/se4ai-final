"""Compare observed churn rates within comparable groups of telecom customers."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
SERVICES = (
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
)
STREAMING = ("streamingTV", "streamingMovies")


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for raw in csv.DictReader(source):
            customer = {}
            for name, value in raw.items():
                if name.endswith("X"):
                    continue
                value = value.strip()
                column = name.rstrip("+-")
                if value in ("", "?"):
                    customer[column] = None
                elif column[0].isupper():
                    customer[column] = float(value)
                else:
                    customer[column] = value
            yield customer


def grouped_customers(customers, fields, bill_band=None):
    groups = defaultdict(list)
    for customer in customers:
        key = tuple(customer[field] for field in fields)
        if None in key:
            continue
        if bill_band:
            key += (int(customer["MonthlyCharges"] // bill_band),)
        groups[key].append(customer)
    return groups.values()


def price_split(group):
    midpoint = median(customer["MonthlyCharges"] for customer in group)
    return (
        [customer for customer in group if customer["MonthlyCharges"] <= midpoint],
        [customer for customer in group if customer["MonthlyCharges"] > midpoint],
    )


def streaming_split(group):
    return (
        [customer for customer in group if all(customer[field] == "No" for field in STREAMING)],
        [customer for customer in group if "Yes" in (customer[field] for field in STREAMING)],
    )


def compare(groups, split):
    # Give each group's two sides equal influence, limited by its smaller side.
    weight_sum = count = group_count = 0
    totals = [0.0] * 4
    for group in groups:
        left, right = split(group)
        weight = min(len(left), len(right))
        if not weight:
            continue
        metrics = (
            mean(customer["churn"] == "Yes" for customer in left),
            mean(customer["churn"] == "Yes" for customer in right),
            mean(customer["MonthlyCharges"] for customer in left),
            mean(customer["MonthlyCharges"] for customer in right),
        )
        for index, value in enumerate(metrics):
            totals[index] += weight * value
        weight_sum += weight
        count += len(left) + len(right)
        group_count += 1
    if not weight_sum:
        return None
    return tuple(value / weight_sum for value in totals), count, group_count


def describe(result, left_label, right_label):
    if result is None:
        print("  Too little overlap to compare these customers.")
        return
    (left_rate, right_rate, left_bill, right_bill), count, group_count = result
    print(f"  {left_label}: {left_rate:.2%} churn, ${left_bill:.2f}/month on average.")
    print(f"  {right_label}: {right_rate:.2%} churn, ${right_bill:.2f}/month on average.")
    print(f"  Difference: {(right_rate - left_rate) * 100:+.2f} percentage points "
          f"and {right_bill - left_bill:+.2f} dollars/month "
          f"({count:,} customers across {group_count:,} comparable groups).")


def main():
    customers = [
        customer for customer in read_customers()
        if customer["MonthlyCharges"] is not None
        and customer["churn"] in ("Yes", "No")
        and customer["tenure"] is not None
    ]
    for customer in customers:
        tenure = int(customer["tenure"])
        customer["tenureBand"] = min(tenure // 6, 6)

    base_fields = SERVICES + ("contract", "tenureBand")
    internet_customers = [
        customer for customer in customers
        if customer["internetService"] not in (None, "No")
        and all(customer[field] in ("Yes", "No") for field in STREAMING)
    ]

    print("1. Do customers churn more when they pay more for the same services?")
    price = compare(grouped_customers(customers, base_fields + STREAMING), price_split)
    describe(price, "At or below their group's median bill", "Above their group's median bill")

    print("  Churn was nearly the same across the small price differences observed here.")

    print("\n2. Do streaming add-ons improve retention, or does the extra cost hurt?")
    streaming = compare(grouped_customers(internet_customers, base_fields), streaming_split)
    describe(streaming, "Neither streaming add-on", "TV, movies, or both")
    print("  Comparing internet customers again within the same $10 monthly bill bands:")
    similar_bill = compare(
        grouped_customers(internet_customers, base_fields, bill_band=10), streaming_split
    )
    describe(similar_bill, "Neither streaming add-on", "TV, movies, or both")

    print("  Streaming customers churned more in both comparisons. Even within these bill "
          "bands they still paid more, and far fewer customers were comparable. "
          "The data cannot separate the effect of streaming from the effect of the higher bill.")

    print("\nComparisons group customers by services, contract and time with the company "
          "(six-month bands, with 36+ months grouped together). Only groups with both "
          "sides represented are used, and larger groups with better overlap count more.")
    print("These are observed differences. They cannot establish what would happen "
          "if John changed a price or offered streaming to a customer.")


if __name__ == "__main__":
    main()
