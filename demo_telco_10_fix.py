"""Compare recorded churn for customers eligible for two retention offers."""

import csv
from collections import defaultdict

from demo_telco_01_remember import DATA, MISSING
from demo_telco_03_remember import churn_rates, show_rate
from demo_telco_04_remember_guess import BILL
from demo_telco_07_blame import CONTROLS, gap, within_bundles
from demo_telco_09_choose_fix import BUNDLE

MONTHLY, ANNUAL = "Month_to_month", "One_year"


def compare(customers, field, before, after):
    """Use service bundles in which both choices are represented."""
    services = tuple(service for service in BUNDLE if service != field)
    bundles = defaultdict(list)
    for row in customers:
        if row[field] in {before, after}:
            bundles[tuple(row[service] for service in services)].append(row)
    comparable = [
        row for bundle in bundles.values()
        if {row[field] for row in bundle} == {before, after}
        for row in bundle
    ]
    controls = tuple(control for control in CONTROLS if control != field)
    estimate, = within_bundles(comparable, services, (field, BILL, *controls), 1)
    return estimate, churn_rates(comparable, field)


def main():
    required = (*BUNDLE, "tenure", BILL, "contract", "paymentMethod", "paperlessBilling")
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        customers = []
        for raw in csv.DictReader(source):
            row = {key: value.strip() for key, value in raw.items()}
            if row["churn"] in {"Yes", "No"} and all(
                row[field] not in MISSING for field in required
            ):
                customers.append(dict(row, TenureMonths=int(row["tenure"])))

    print("Free tech support for first-year month-to-month customers")
    first_year = [row for row in customers if row["contract"] == MONTHLY
                  and 0 <= row["TenureMonths"] <= 12]
    eligible = sum(row["techSupport"] == "No" for row in first_year)
    estimate, rates = compare(first_year, "techSupport", "No", "Yes")
    print(f"{eligible:,} first-year customers had internet service without tech support.")
    show_rate("Without tech support, in comparable plans", rates["No"])
    show_rate("With tech support, in comparable plans", rates["Yes"])
    print(f"Estimated churn change with tech support at the same monthly bill "
          f"is {gap(estimate)}.")

    print("\nDiscount to move month-to-month customers onto one-year contracts")
    results = []
    for name, low, high in (("First year (0–12 months)", 0, 12),
                            ("13–24 months", 13, 24),
                            ("25–48 months", 25, 48),
                            ("49+ months", 49, float("inf"))):
        segment = [row for row in customers if low <= row["TenureMonths"] <= high]
        estimate, rates = compare(segment, "contract", MONTHLY, ANNUAL)
        results.append((estimate, name, rates))
    for estimate, name, rates in sorted(results):
        monthly, _, monthly_count = rates[MONTHLY]
        annual, _, annual_count = rates[ANNUAL]
        print(f"- {name} — estimated change {gap(estimate)}. "
              f"Observed churn was {monthly:.1%} among {monthly_count:,} monthly "
              f"customers and {annual:.1%} among {annual_count:,} one-year customers.")

    print("\nThe estimates compare customers with the same other services and account for "
          "monthly bill, tenure, payment method and paperless billing. The records show "
          "existing plans. A pilot would measure how many customers accept either offer "
          "and how much churn the offer actually prevents.")


if __name__ == "__main__":
    main()
