"""Compare churn by monthly bill and streaming subscriptions."""

import csv
from collections import defaultdict
from math import sqrt
from statistics import mean

from demo_telco_01_remember import DATA, MISSING
from demo_telco_04_remember_guess import BILL, monthly_bill
from demo_telco_05_blame import design, factor, solve


SERVICES = ("phoneService", "multipleLines", "internetService", "onlineSecurity",
            "onlineBackup", "deviceProtection", "techSupport")
STREAMING = ("streamingTV", "streamingMovies")
CONTROLS = ("contract", "TenureMonths", "paymentMethod", "paperlessBilling")


def within_bundles(customers, services, fields, targets):
    """Fit churn differences using only variation within the same service bundle."""
    bundles = defaultdict(list)
    for index, row in enumerate(customers):
        bundles[tuple(row[field] for field in services)].append(index)

    def center(values):
        centered = list(values)
        for indexes in bundles.values():
            average = mean(values[index] for index in indexes)
            for index in indexes:
                centered[index] -= average
        return centered

    encoded, _ = design(customers, fields)
    columns = [center(column) for column in encoded[1:]]
    outcomes = center([int(row["churn"] == "Yes") for row in customers])
    lower = factor(columns)
    coefficients = solve(lower, [sum(x * y for x, y in zip(col, outcomes))
                                 for col in columns])
    rows = list(zip(*columns))
    residuals = [y - sum(x * b for x, b in zip(row, coefficients))
                 for y, row in zip(outcomes, rows)]
    estimates = []
    for index in range(targets):
        weights = solve(lower, [int(i == index) for i in range(len(columns))])
        error = sqrt(sum((residual * sum(x * w for x, w in zip(row, weights))) ** 2
                         for row, residual in zip(rows, residuals)))
        estimates.append((coefficients[index], error))
    return estimates


def gap(estimate, scale=1):
    effect, error = (100 * scale * value for value in estimate)
    return (f"{effect:+.2f} percentage points "
            f"(95% interval {effect - 1.96 * error:+.2f} to {effect + 1.96 * error:+.2f})")


def main():
    required = (*SERVICES, *STREAMING, "tenure", "contract", "paymentMethod",
                "paperlessBilling", BILL)
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        customers = [dict(row, TenureMonths=row["tenure"])
                     for raw in csv.DictReader(source)
                     if (row := {key: value.strip() for key, value in raw.items()})
                     and row["churn"] in {"Yes", "No"}
                     and all(row[field] not in MISSING for field in required)]

    print("Monthly bills and churn")
    price, = within_bundles(customers, SERVICES + STREAMING, (BILL, *CONTROLS), 1)
    bills = [monthly_bill(row) for row in customers]
    # The shared design scales numeric columns by their observed range.
    print(f"Across {len(customers):,} customers, a $10 higher monthly bill was associated "
          f"with a churn difference of {gap(price, 10 / (max(bills) - min(bills)))}.")
    print("The comparison holds the full service bundle fixed and accounts for contract, "
          "time as a customer, payment method and paperless billing.")
    print("The range spans both lower and higher churn, so the link to price is unclear.")

    internet = [dict(row, streamingCount=str(sum(row[field] == "Yes" for field in STREAMING)))
                for row in customers if row["internetService"] in {"DSL", "Fiber_optic"}]
    fields = ("streamingCount", *CONTROLS)
    including_bill_difference = within_bundles(internet, SERVICES, fields, 2)
    at_same_bill = within_bundles(internet, SERVICES, (*fields, BILL), 2)

    print(f"\nStreaming add-ons and churn among {len(internet):,} internet customers")
    print("Each comparison is against no streaming, holding other services fixed and "
          "accounting for contract, tenure, payment method and paperless billing.")
    for name, overall, adjusted in zip(("One add-on", "Both add-ons"),
                                       including_bill_difference, at_same_bill):
        print(f"- {name}, allowing monthly bills to differ — {gap(overall)}.")
        print(f"- {name}, comparing at the same monthly bill — {gap(adjusted)}.")

    print("One add-on showed no clear retention benefit. Customers with both add-ons "
          "left more often at the bills they actually paid. The same-bill estimates "
          "are too uncertain to tell whether higher bills explain the difference.")
    print("These are estimates from a customer snapshot. A small randomized offer could "
          "test whether a streaming promotion or a bill discount actually changes churn.")


if __name__ == "__main__":
    main()
