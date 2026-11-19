"""Identify the strongest single churn indicator and compare fiber with DSL."""

from bisect import bisect_right
from math import log2
from statistics import quantiles

from demo_telco_01_remember import SERVICE_FIELDS, read_customers
from demo_telco_02_remember import MONTHLY_CHARGES
from demo_telco_03_remember import churn_by, show_rate
from demo_telco_07_blame import compare, show_churn

INTERNET = "internetService"
FIBER = "Fiber_optic"
LABELS = {"contract": "Contract term", "tenure": "Time as a customer"}


def entropy(rate):
    return -sum(p * log2(p) for p in (rate, 1 - rate) if p)


def show_best_fact(customers):
    def uncertainty(field):
        cuts = []
        if field == "tenure" or (field[0].isupper() and field != "SeniorCitizen"):
            values = [c[field] for c in customers if c[field] is not None]
            if len(values) > 1:
                cuts = sorted(set(quantiles(values, n=4, method="inclusive")))
        rows = []
        for customer in customers:
            value = customer[field]
            group = "Missing" if value is None else bisect_right(cuts, value) if cuts else value
            rows.append({field: group, "churn": customer["churn"]})
        rates = churn_by(rows, field)
        return sum(total * entropy(rate) for rate, _, total in rates.values()) / len(customers)

    fields = [field for field in customers[0] if field not in ("customerID", "churn")]
    best = min(fields, key=uncertainty)
    print("Which single customer fact tells us the most about who leaves?")
    print(f"  {LABELS.get(best, best)} was the strongest single indicator in these records.")
    print("  It reduced uncertainty about who left the most when each fact was examined on its own.")
    if best == "contract":
        rates = churn_by(customers, best)
        for value, label in (("Month_to_month", "Month-to-month"), ("One_year", "One-year"),
                             ("Two_year", "Two-year")):
            if value in rates:
                show_rate(f"{label} contract", rates[value])


def show_internet(customers):
    print("\nDoes faster internet reduce churn?")
    rates = churn_by(customers, INTERNET)
    for value, label in ((FIBER, "Fiber"), ("DSL", "DSL"), ("No", "No internet")):
        show_rate(label, rates[value])

    fields = (*SERVICE_FIELDS, MONTHLY_CHARGES)
    rows = [c for c in customers if c[INTERNET] in (FIBER, "DSL")
            and all(c[field] is not None for field in fields)]
    count, churn, _ = compare(rows, SERVICE_FIELDS, lambda c: c[INTERNET] == FIBER)
    print(f"  The adjusted fiber and DSL comparison used {count:,} customers with matching"
          " phone services and internet add-ons.")
    print("  It also accounted for contract term, tenure, billing, payment method and demographics.")
    show_churn("For fiber compared with DSL", churn)
    print("  Fiber customers left more often in these records. The records show service type,"
          " and the effect of upgrading a customer to faster internet remains unknown.")


def main():
    customers = [c for c in read_customers() if c["churn"] in ("Yes", "No")]
    show_best_fact(customers)
    show_internet(customers)


if __name__ == "__main__":
    main()
