"""Compare observed churn in comparable groups for two proposed offers."""

import csv
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "Month_to_month"
ANNUAL = "One_year"
INTERNET = {"DSL": "DSL", "Fiber_optic": "Fiber optic", "No": "No internet"}
MIN_PER_GROUP = 10


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            if (row["tenure"] in {"?", ""} or row["churn"] not in {"Yes", "No"}
                    or row["internetService"] not in INTERNET):
                continue
            # The MOOT file labels tenure lowercase, but its values are months.
            row["tenure"] = int(row["tenure"])
            yield row


def compare(customers, exposure, current, comparison, tenure_band):
    """Weight each comparison group's churn rate by its eligible customer count."""
    groups = defaultdict(lambda: ([], []))
    for row in customers:
        value = row[exposure]
        if value in (current, comparison):
            key = (row["internetService"], tenure_band(row["tenure"]))
            groups[key][int(value == comparison)].append(row["churn"] == "Yes")

    eligible = covered = observed = 0
    expected = 0.0
    for before, after in groups.values():
        eligible += len(before)
        if min(len(before), len(after)) >= MIN_PER_GROUP:
            covered += len(before)
            observed += sum(before)
            expected += len(before) * sum(after) / len(after)

    if not covered:
        return eligible, 0, None, None
    return eligible, covered, observed / covered, expected / covered


def describe(result):
    eligible, covered, before, after = result
    if not covered:
        return f"Too few comparable customers (0 of {eligible:,} covered)."
    drop = 100 * (before - after)
    return (f"{before:.1%} vs {after:.1%} churn ({abs(drop):.1f} percentage points "
            f"{'lower' if drop >= 0 else 'higher'}; {covered:,} of {eligible:,} "
            "eligible customers covered).")


def main():
    customers = list(load_customers())

    print("1. Free tech support for first-year month-to-month customers")
    first_year = [
        row for row in customers
        if row["contract"] == MONTHLY and row["tenure"] <= 12
        and row["internetService"] != "No"
    ]
    support = compare(first_year, "techSupport", "No", "Yes",
                      lambda months: (months <= 3, months <= 6))
    print("   " + describe(support))
    print("   This covers internet customers who don't already have tech support.")

    print("\n2. Discount to switch month-to-month customers to a one-year contract")
    segments = []
    for service, label in INTERNET.items():
        for low, high, period in ((0, 12, "first year"), (13, 24, "second year"),
                                  (25, float("inf"), "over two years")):
            members = [
                row for row in customers
                if row["internetService"] == service and low <= row["tenure"] <= high
            ]
            result = compare(members, "contract", MONTHLY, ANNUAL,
                             lambda months: (max(months, 1) - 1) // 6)
            if result[0]:
                segments.append((f"{label}, {period}", result))

    def rank(segment):
        _, covered, before, after = segment[1]
        return before - after if covered else float("-inf")

    for label, result in sorted(segments, key=rank, reverse=True):
        print(f"   {label} — {describe(result)}")

    print("\nHow to read these figures")
    print("   We compare customers with the same internet type and similar tenure.")
    print(f"   A comparison needs at least {MIN_PER_GROUP} customers on each side.")
    print("   The figures come from customers' observed plans and add-ons. Customers")
    print("   may have chosen them for reasons that also affect churn. The data can't")
    print("   tell us how many customers would accept either offer, or how much churn")
    print("   the offers themselves would prevent. A small randomized pilot could")
    print("   measure those effects before committing the budget.")


if __name__ == "__main__":
    main()
