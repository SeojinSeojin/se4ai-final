"""Compare churn for two proposed retention offers."""

from demo_telco_01_remember import DATA, read_customers
from demo_telco_07_blame import (
    BUNDLE, MONTHLY, churned, comparisons, controls, estimate, monthly_bill,
    report, within,
)


MONTH_TO_MONTH = "Month_to_month"
ONE_YEAR = "One_year"
INTERNET_SEGMENTS = (
    ("Fiber_optic", "Fiber internet"),
    ("DSL", "DSL internet"),
    ("No", "No internet service"),
)


def adjusted_gap(rows, field, offered_value, same_bill=False):
    def has_option(row):
        return row[field] == offered_value

    groups = comparisons(rows, tuple(name for name in BUNDLE if name != field), has_option)
    if not groups:
        return None
    columns = controls(groups)
    if same_bill:
        columns.append(within(groups, monthly_bill))
    return estimate(groups, has_option, churned, columns), sum(map(len, groups))


def tech_support_offer(rows):
    print("1. Free tech support for month-to-month customers in their first year")
    eligible = [row for row in rows if row["contract"] == MONTH_TO_MONTH
                and 0 <= int(row["tenure"]) <= 12 and row["techSupport"] in {"Yes", "No"}]
    comparison = adjusted_gap(eligible, "techSupport", "Yes", same_bill=True)
    if comparison:
        gap, count = comparison
        print(f"  Compared {count:,} internet customers with the same other services, "
              "accounting for monthly bill, tenure and billing preferences.")
        report("Estimated change in churn with tech support", gap)
    else:
        print("  There were too few comparable customers to estimate a difference.")
    print("  The records show who had support. How many would accept a free offer "
          "and how much the offer itself would change churn are unknown.")


def contract_offer(rows):
    print("\n2. Discount to move month-to-month customers to a one-year contract")
    eligible = [row for row in rows if row["contract"] in {MONTH_TO_MONTH, ONE_YEAR}]
    results = []
    for service, label in INTERNET_SEGMENTS:
        segment = [row for row in eligible if row["internetService"] == service]
        comparison = adjusted_gap(segment, "contract", ONE_YEAR)
        if comparison:
            gap, count = comparison
            results.append((gap, label, count))

    if results:
        print("  Ranked by the estimated drop in churn for customers on one-year contracts. "
              "The comparison accounts for service bundles, tenure and billing preferences.")
        for gap, label, count in sorted(results):
            report(f"{label} ({count:,} customers compared)", gap)
    else:
        print("  There were too few comparable customers to rank the segments.")
    print("  The figures compare existing contracts. Discount take-up and the churn "
          "reduction from offering a discount are unknown.")


def main():
    required = (*BUNDLE, "tenure", "paymentMethod", "paperlessBilling", MONTHLY)
    rows = [row for _, row in read_customers(DATA) if row["churn"] in {"Yes", "No"}
            and all(row[field] is not None for field in required)]
    tech_support_offer(rows)
    contract_offer(rows)


if __name__ == "__main__":
    main()
