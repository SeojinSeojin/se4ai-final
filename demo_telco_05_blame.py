"""Describe fiber churn and estimate adjusted differences by payment method."""

from math import sqrt
from statistics import mean, median

from demo_marketing_01_remember import read_moot
from demo_marketing_05_blame import describe
from demo_telco_01_remember import DATA
from demo_telco_04_remember_guess import CHARGE


PAYMENT = "paymentMethod"
PAYMENT_LABELS = {
    "Bank_transfer_(automatic)": "Automatic bank transfer",
    "Credit_card_(automatic)": "Automatic credit card",
    "Electronic_check": "Electronic check",
    "Mailed_check": "Mailed check",
}


def print_fiber(customers):
    print("What do fiber customers who leave have in common?")
    fiber = [row for row in customers if row["internetService"] == "Fiber_optic"]
    left = [row for row in fiber if row["churn"] == "Yes"]
    stayed = [row for row in fiber if row["churn"] == "No"]
    print(f"Among {len(fiber):,} fiber customers, {len(left):,} left "
          f"({len(left) / len(fiber):.1%}) and {len(stayed):,} stayed.")
    print("Comparing customers who left with customers who stayed:")
    for label, column, value in (
        ("Had a month-to-month contract", "contract", "Month_to_month"),
        ("Had no online security", "onlineSecurity", "No"),
        ("Had no tech support", "techSupport", "No"),
        ("Paid by electronic check", PAYMENT, "Electronic_check"),
    ):
        rates = [mean(row[column] == value for row in group if row[column] is not None)
                 for group in (left, stayed)]
        print(f"- {label}: {rates[0]:.1%} vs {rates[1]:.1%}.")
    months = [median(int(row["tenure"]) for row in group if row["tenure"] is not None)
              for group in (left, stayed)]
    print(f"- Typical time with the company (median): {months[0]:g} vs {months[1]:g} months.")
    describe(left, stayed, (("Monthly bills in dollars", CHARGE, ".2f"),))


def dot(first, second):
    return sum(a * b for a, b in zip(first, second))


def residual(column, basis):
    for direction in basis:
        weight = dot(column, direction)
        column = [value - weight * unit for value, unit in zip(column, direction)]
    return column


def orthonormal(columns):
    basis = []
    for column in columns:
        remainder = residual(column, basis)
        length = sqrt(dot(remainder, remainder))
        # Service-status indicators can duplicate information in other columns.
        if length > 1e-8:
            basis.append([value / length for value in remainder])
    return basis


def print_payment(customers):
    print("\nDoes payment method matter after accounting for other customer details?")
    fields = [name for name in customers[0] if name not in ("customerID", "churn")]
    rows = [row for row in customers if all(row[name] not in (None, "") for name in fields)]
    controls = [[1] * len(rows)]
    for name in fields:
        if name == PAYMENT:
            continue
        values = [row[name] for row in rows]
        if name[0].isupper() or name == "tenure":
            # Tenure is stored as text in this file but measures months.
            controls.append([float(value) for value in values])
        else:
            for level in sorted(set(values))[1:]:
                controls.append([value == level for value in values])

    reference, *methods = PAYMENT_LABELS
    indicators = {method: [row[PAYMENT] == method for row in rows] for method in methods}
    outcome = [row["churn"] == "Yes" for row in rows]
    basis = orthonormal(controls)
    unexplained = residual(outcome, orthonormal(basis + list(indicators.values())))
    print(f"A regression compares {len(rows):,} complete records, accounting for every "
          f"other recorded customer detail except the account ID. "
          f"It leaves out {len(customers) - len(rows):,} records with missing details.")
    print(f"Estimated churn difference compared with {PAYMENT_LABELS[reference].lower()} "
          "(percentage points, with 95% confidence intervals):")
    for method in methods:
        others = [column for key, column in indicators.items() if key != method]
        variation = residual(indicators[method], orthonormal(basis + others))
        weight = dot(variation, variation)
        difference = dot(variation, outcome) / weight
        error = sqrt(sum((x * e) ** 2 for x, e in zip(variation, unexplained))) / weight
        print(f"- {PAYMENT_LABELS[method]}: {100 * difference:+.1f} "
              f"({100 * (difference - 1.96 * error):+.1f} to "
              f"{100 * (difference + 1.96 * error):+.1f}).")
    print("Electronic check is associated with higher churn after adjustment. "
          "The differences for automatic credit card and mailed check are within sampling uncertainty. "
          "These records alone cannot show whether switching payment methods would reduce churn.")


def main():
    customers = [row for row in read_moot(DATA) if row["churn"] in ("Yes", "No")]
    print_fiber(customers)
    print_payment(customers)


if __name__ == "__main__":
    main()
