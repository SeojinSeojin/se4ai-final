"""Compare churn among telco customers with similar services and contracts."""

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
BASE_SERVICES = (
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
)
STREAMING = ("streamingTV", "streamingMovies")
CONTEXT = BASE_SERVICES + ("contract",)
REQUIRED = CONTEXT + STREAMING + ("tenure", "MonthlyCharges", "churn")


@dataclass(frozen=True)
class Customer:
    context: tuple
    streaming: tuple
    bill: float
    churned: bool


def load_customers():
    customers = []
    skipped = 0
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = {
            header.rstrip("+-"): header
            for header in reader.fieldnames
            if not header.endswith("X")
        }
        for row in reader:
            values = {}
            for name in REQUIRED:
                header = columns[name]
                raw = (row[header] or "").strip()
                if raw in ("?", ""):
                    break
                values[name] = float(raw) if header[0].isupper() else raw
            else:
                # Tenure is symbolic in the header but represents months.
                months = int(values["tenure"])
                tenure_band = sum(months >= cutoff for cutoff in (6, 12, 24, 48))
                customers.append(Customer(
                    tuple(values[name] for name in CONTEXT) + (tenure_band,),
                    tuple(values[name] for name in STREAMING),
                    values["MonthlyCharges"],
                    values["churn"] == "Yes",
                ))
                continue
            skipped += 1
    return customers, skipped


def group_customers(customers, key):
    groups = defaultdict(list)
    for customer in customers:
        groups[key(customer)].append(customer)
    return groups.values()


def price_splits(groups):
    for group in groups:
        midpoint = median(customer.bill for customer in group)
        yield (
            [customer for customer in group if customer.bill < midpoint],
            [customer for customer in group if customer.bill > midpoint],
        )


def streaming_splits(groups):
    for group in groups:
        yield (
            [customer for customer in group if "Yes" not in customer.streaming],
            [customer for customer in group if "Yes" in customer.streaming],
        )


def describe(splits):
    weight_sum = low_churn = high_churn = bill_gap = 0
    count = groups = 0
    for low, high in splits:
        if not low or not high:
            continue
        # Give both sides equal influence within a group and downweight
        # groups where one side has very few customers.
        weight = len(low) * len(high) / (len(low) + len(high))
        weight_sum += weight
        low_churn += weight * sum(c.churned for c in low) / len(low)
        high_churn += weight * sum(c.churned for c in high) / len(high)
        bill_gap += weight * (
            sum(c.bill for c in high) / len(high)
            - sum(c.bill for c in low) / len(low)
        )
        count += len(low) + len(high)
        groups += 1

    if not weight_sum:
        print("  There were too few comparable customers to estimate a difference.")
        return

    first = 100 * low_churn / weight_sum
    second = 100 * high_churn / weight_sum
    print(f"  Churn was {first:.1f}% in the first group and {second:.1f}% in the second.")
    print(f"  Difference in churn (second minus first) = {second - first:+.1f} percentage points.")
    print(f"  Difference in monthly bills (second minus first) = ${bill_gap / weight_sum:+.2f}.")
    print(f"  Based on {count:,} customers across {groups:,} comparable groups.")


def main():
    customers, skipped = load_customers()
    print(f"Telco churn analysis for John | {len(customers):,} usable customers")
    if skipped:
        print(f"Excluded {skipped:,} rows missing a field used in the comparisons.")
    print("Comparisons use the same phone and internet services, other add-ons,")
    print("contract type, and time as a customer in broad bands.")
    print("Groups with better representation on both sides get more weight.")

    print("\n1. How much do monthly charges matter for the same services?")
    print("  First group paid below its group's median bill. Second group paid above it.")
    print("  Both groups had the same streaming add-ons within each service group.")
    describe(price_splits(group_customers(
        customers, lambda c: c.context + c.streaming
    )))

    internet_customers = [
        customer for customer in customers
        if customer.context[BASE_SERVICES.index("internetService")] != "No"
    ]
    print("\n2. Do streaming add-ons help customers stay?")
    print("  First group had no streaming. Second group had streaming TV, movies, or both.")
    print("  Comparing internet customers at the bills they actually paid.")
    describe(streaming_splits(group_customers(
        internet_customers, lambda c: c.context
    )))

    print("\n  Comparing no streaming with streaming within the same $5 monthly bill range.")
    describe(streaming_splits(group_customers(
        internet_customers, lambda c: c.context + (int(c.bill // 5),)
    )))
    print("\nThe streaming comparison at actual bills combines the add-on and the higher bill.")
    print("These data cannot tell us how much of the churn difference comes from either one.")
    print("Customers may also differ in other ways, so these comparisons do not predict")
    print("what would happen if John changed the price or offered streaming.")


if __name__ == "__main__":
    main()
