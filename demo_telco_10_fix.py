"""Use historical churn comparisons to prioritize two retention offers."""

from collections import Counter

from demo_telco_01_remember import read_customers
from demo_telco_02_remember import MONTHLY_CHARGES
from demo_telco_03_remember import churn_by, show_rate
from demo_telco_07_blame import SERVICES, compare, show_churn

MONTHLY = "Month_to_month"
ANNUAL = "One_year"
TENURE_SEGMENTS = ((1, 12, "1–12 months"), (13, 24, "13–24 months"),
                   (25, 48, "25–48 months"), (49, 72, "49–72 months"))
INTERNET_SEGMENTS = (("DSL", "DSL"), ("Fiber_optic", "Fiber"), ("No", "No internet"))


def assess_support(customers):
    print("Free tech support for month-to-month customers in their first year")
    eligible = [c for c in customers if c["contract"] == MONTHLY and 1 <= c["tenure"] <= 12
                and c["techSupport"] in ("Yes", "No")]
    rates = churn_by(eligible, "techSupport")
    for value, label in (("No", "Without tech support"), ("Yes", "With tech support")):
        if value in rates:
            show_rate(label, rates[value])

    other_services = tuple(field for field in SERVICES if field != "techSupport")
    count, churn, _ = compare(eligible, other_services, lambda c: c["techSupport"] == "Yes",
                              include_bill=True)
    print(f"  Compared {count:,} customers with the same other services, accounting for"
          " monthly bills, tenure, billing and household details.")
    show_churn("With tech support versus without", churn)
    print("  The churn drop from offering support for free is unknown. To measure it,"
          " randomly offer free support to some eligible internet customers who lack it.")


def rank_contract_segments(customers):
    print("\nDiscount to switch from month-to-month to a one-year contract")
    # The shared comparison normally adjusts for contract. Here it is the exposure.
    rows = [dict(c, contract=None, one_year=c["contract"] == ANNUAL)
            for c in customers if c["contract"] in (MONTHLY, ANNUAL)]
    estimates = []
    sparse = []
    for low, high, tenure_label in TENURE_SEGMENTS:
        for service, service_label in INTERNET_SEGMENTS:
            segment = [c for c in rows if low <= c["tenure"] <= high
                       and c["internetService"] == service]
            counts = Counter(c["one_year"] for c in segment)
            label = f"{service_label}, {tenure_label}"
            if min(counts[False], counts[True]) < 30:
                sparse.append(label)
                continue
            count, churn, _ = compare(segment, SERVICES, lambda c: c["one_year"],
                                      include_bill=True)
            if churn is not None:
                estimates.append((churn[0], label, churn, count, counts[False]))

    print("  Ranked by the historical churn difference for one-year versus monthly"
          " customers with the same services, accounting for tenure, bills, billing"
          " and household details. Segments need at least 30 records per contract type.")
    print("  A negative difference means fewer customers left on one-year contracts.")
    for _, label, churn, count, monthly_count in sorted(estimates):
        show_churn(f"{label} ({count:,} compared, {monthly_count:,} month-to-month"
                   " customers in the segment)", churn)
    if sparse:
        print("  Too few records to rank " + "; ".join(sparse) + ".")

    candidates = [item for item in estimates if item[0] + item[2][1] < 0]
    if candidates:
        print(f"  For a small pilot, start with {min(candidates)[1]}, the largest estimated"
              " drop among segments whose interval stays below zero.")
    print("  These records cannot tell us how many customers would accept a discount"
          " or how much churn the offer would prevent. A randomized pilot can measure"
          " both before John commits more of the budget.")


def main():
    customers = [c for c in read_customers() if c["churn"] in ("Yes", "No")
                 and all(c[field] is not None for field in (*SERVICES, "tenure",
                                                            MONTHLY_CHARGES))]
    assess_support(customers)
    rank_contract_segments(customers)


if __name__ == "__main__":
    main()
