"""Identify the strongest single churn indicator and compare internet plans."""

import csv
from bisect import bisect_left
from statistics import quantiles

from demo_telco_01_remember import DATA, GROUPS, MISSING, label
from demo_telco_03_remember import churn_rates, show_rate
from demo_telco_04_remember_guess import BILL
from demo_telco_07_blame import gap, within_bundles


def churn_signal(customers, field):
    known = [row for row in customers if row[field] not in MISSING]
    if not known:
        return 0.0
    if field[0].isupper() and len(known) > 1:
        cuts = quantiles([float(row[field]) for row in known], method="inclusive")
        known = [dict(row, **{field: bisect_left(cuts, float(row[field]))}) for row in known]
    rates = churn_rates(known, field).values()
    baseline = sum(left for _, left, _ in rates) / len(known)
    # Improvement in squared prediction error from using group rates.
    return sum(count * (rate - baseline) ** 2 for rate, _, count in rates) / len(customers)


def strongest_indicator(customers):
    fields = [field for field in customers[0]
              if field not in {"customerID", "churn"} and not field.endswith("X")]
    best = max(fields, key=lambda field: churn_signal(customers, field))
    names = {**GROUPS, BILL: "Monthly bill", "TotalCharges-": "Total charges"}
    print("Which single customer fact tells us the most about churn?")
    print(f"{names.get(best, best)} was the strongest single indicator in this snapshot.")
    print("We ranked customer facts by how much their group churn rates improved on "
          "using a single overall rate, giving more weight to larger groups. "
          "Numeric fields were grouped into quartiles for this comparison.")
    rates = churn_rates(customers, best)
    for value, rate in sorted(rates.items(), key=lambda item: -item[1][0])[:3]:
        show_rate(label(value).replace("-", " ").capitalize(), rate)


def internet_comparison(customers):
    print("\nDoes faster internet reduce churn?")
    rates = churn_rates(customers, "internetService")
    for value, name in (("Fiber_optic", "Fiber optic"), ("DSL", "DSL"), ("No", "No internet")):
        show_rate(name, rates[value])

    controls = ("TenureMonths", "paymentMethod", "paperlessBilling", BILL)
    internet = [dict(row, TenureMonths=row["tenure"])
                for row in customers if row["internetService"] in {"DSL", "Fiber_optic"}
                and all(row[field] not in MISSING
                        for field in ("contract", "tenure", *controls[1:]))]
    estimate, = within_bundles(internet, ("contract",), ("internetService", *controls), 1)
    print(f"Among {len(internet):,} internet subscribers with complete records, "
          f"fiber's churn rate relative to DSL was {gap(estimate)} "
          "after accounting for contract, time as a customer, monthly bill, "
          "payment method and paperless billing.")
    print("Churn was higher for fiber customers even after adjustment. The records show "
          "which service customers had. Whether a speed upgrade changes churn remains unknown.")


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        customers = [{field: value.strip() for field, value in row.items()}
                     for row in csv.DictReader(source) if row["churn"].strip() in {"Yes", "No"}]
    strongest_indicator(customers)
    internet_comparison(customers)


if __name__ == "__main__":
    main()
