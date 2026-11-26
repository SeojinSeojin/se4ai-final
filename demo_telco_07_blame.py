"""Compare churn rates within groups of customers with similar service plans."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
BASE_PLAN = (
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport", "contract",
)
STREAMING = ("streamingTV", "streamingMovies")


def load_customers():
    """Parse MOOT headers and keep rows complete for the comparisons."""
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = {
            header.rstrip("+-"): header
            for header in reader.fieldnames
            if not header.endswith("X")
        }
        needed = (*BASE_PLAN, *STREAMING, "tenure", "MonthlyCharges", "churn")
        for row in reader:
            customer = {}
            for name in needed:
                header = columns[name]
                value = row[header].strip()
                if value in ("", "?"):
                    break
                customer[name] = float(value) if header[0].isupper() else value
            else:
                # Tenure is symbolic under MOOT, but its values denote months.
                customer["tenure_band"] = int(customer["tenure"]) // 12
                customer["left"] = customer["churn"].lower() == "yes"
                yield customer


def grouped(customers, fields, bill_band=False):
    groups = defaultdict(list)
    for customer in customers:
        key = tuple(customer[field] for field in (*fields, "tenure_band"))
        if bill_band:
            key += (int(customer["MonthlyCharges"] // 5),)
        groups[key].append(customer)
    return groups.values()


def compare(groups, side_for):
    """Average differences using weights that favor groups with both sides."""
    weight_sum = churn_gap = bill_gap = 0.0
    compared = 0
    for group in groups:
        side = side_for(group)
        lower, higher = [], []
        for customer in group:
            label = side(customer)
            if label is not None:
                (higher if label else lower).append(customer)
        if not lower or not higher:
            continue
        size = len(lower) + len(higher)
        weight = len(lower) * len(higher) / size
        weight_sum += weight
        compared += size
        churn_gap += weight * (
            mean(c["left"] for c in higher) - mean(c["left"] for c in lower)
        )
        bill_gap += weight * (
            mean(c["MonthlyCharges"] for c in higher)
            - mean(c["MonthlyCharges"] for c in lower)
        )
    if not weight_sum:
        return None
    return 100 * churn_gap / weight_sum, bill_gap / weight_sum, compared


def price_side(group):
    midpoint = median(c["MonthlyCharges"] for c in group)

    def side(customer):
        bill = customer["MonthlyCharges"]
        if bill != midpoint:
            return bill > midpoint
        return None

    return side


def streaming_side(_group):
    return lambda customer: any(customer[field] == "Yes" for field in STREAMING)


def report(label, result, eligible):
    if result is None:
        print(f"{label}: Too little overlap to compare churn.")
        return
    churn_gap, bill_gap, compared = result
    if abs(churn_gap) < 0.05:
        churn = "about the same churn rate"
    else:
        direction = "higher" if churn_gap > 0 else "lower"
        churn = f"a {abs(churn_gap):.1f} percentage point {direction} churn rate"
    bill_direction = "more" if bill_gap >= 0 else "less"
    print(f"{label} had {churn} and paid ${abs(bill_gap):.2f} "
          f"{bill_direction} per month on average.")
    print(f"  Comparison covered {compared:,} of {eligible:,} eligible customers.")


def main():
    customers = list(load_customers())
    internet_customers = [
        c for c in customers if c["internetService"] in ("DSL", "Fiber_optic")
    ]

    print("1. How does the monthly price relate to churn for the same services?")
    print("   Within groups with the same services, streaming choices and contract")
    print("   type and similar tenure, we compared bills above and below the median.")
    report("   Customers with higher bills",
           compare(grouped(customers, (*BASE_PLAN, *STREAMING)), price_side),
           len(customers))

    print("\n2. Do streaming add-ons help retention?")
    print("   Among internet customers with the same other services and contract")
    print("   type and similar tenure, we compared customers with any streaming")
    print("   add-on with customers who had neither.")
    report("   Customers with streaming",
           compare(grouped(internet_customers, BASE_PLAN), streaming_side),
           len(internet_customers))
    similar_bills = compare(
        grouped(internet_customers, BASE_PLAN, bill_band=True), streaming_side
    )
    if similar_bills is None:
        print("   No comparable groups had both streaming choices in the same $5")
        print("   bill band. These data cannot tell us how much of the churn gap")
        print("   comes from the higher bill versus the streaming add-ons.")
    else:
        report("   Within the same $5 monthly bill band, customers with streaming",
               similar_bills, len(internet_customers))

    print("\nGroups with a better balance between the two sides carry more weight.")
    print("Tenure was grouped in 12-month bands. Each comparison uses customers")
    print("from groups with both sides represented, so the groups can differ.")
    print("These are observed differences. They do not establish what would")
    print("happen if the company changed prices or offered streaming.")


if __name__ == "__main__":
    main()
