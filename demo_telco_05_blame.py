"""Describe fiber churn and estimate adjusted payment-method differences."""
from math import sqrt
from statistics import mean

from demo_marketing_03_certify import split
from demo_telco_01_remember import DATA, customers, summarize, tenure_band
from demo_telco_02_remember import MONTHLY

PAYMENT = "paymentMethod"
BASELINE = "Bank_transfer_(automatic)"


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def residual(values, basis):
    for unit in basis:
        projection = dot(values, unit)
        values = [value - projection * weight for value, weight in zip(values, unit)]
    return values


def basis_for(columns, basis=()):
    basis = list(basis)
    for column in columns:
        remaining = residual(column, basis)
        length = sqrt(dot(remaining, remaining))
        # Some service indicators are exact combinations of other indicators.
        if length > 1e-8:
            basis.append([value / length for value in remaining])
    return basis


def payment_comparison(rows):
    fields = [name for name in rows[0] if name not in {"customerID", "churn", PAYMENT}]
    complete = [row for row in rows if all(row[name] is not None for name in [*fields, PAYMENT])]
    controls = [[1] * len(complete)]
    for name in fields:
        values = [row[name] for row in complete]
        if name[0].isupper():
            controls.append(values)
        else:
            controls.extend([value == level for value in values] for level in sorted(set(values))[1:])

    controls = basis_for(controls)
    methods = sorted({row[PAYMENT] for row in complete} - {BASELINE})
    payments = {method: [row[PAYMENT] == method for row in complete] for method in methods}
    churn = [row["churn"] == "Yes" for row in complete]
    errors = residual(churn, basis_for(payments.values(), controls))

    print(f"Across {len(complete):,} customers with complete records, the model accounts for all")
    print("recorded customer, service and billing fields other than the customer ID.")
    print("Estimated churn difference versus automatic bank transfer:")
    for method in methods:
        other_payments = [column for name, column in payments.items() if name != method]
        weights = residual(payments[method], basis_for(other_payments, controls))
        weight_square = dot(weights, weights)
        difference = dot(weights, churn) / weight_square
        # Heteroskedasticity-robust standard error for the adjusted difference.
        weighted_errors = [weight * error for weight, error in zip(weights, errors)]
        margin = 1.96 * sqrt(dot(weighted_errors, weighted_errors)) / weight_square
        label = method.replace("_", " ").capitalize()
        print(f"  {label}: {100 * difference:+.1f} percentage points "
              f"(95% interval {100 * (difference - margin):+.1f} to {100 * (difference + margin):+.1f})")

    print("Electronic check stands out as having higher churn. The estimates for automatic")
    print("credit card and mailed check are consistent with automatic bank transfer.")
    print("These are estimates from a linear model of churn. The records alone cannot")
    print("tell us whether switching how someone pays would change their chance of leaving.")


def main():
    rows = [row for _, row in customers(DATA) if row["churn"] in {"Yes", "No"}]
    fiber = [row for row in rows if row["internetService"] == "Fiber_optic"]
    left, stayed = split(fiber, "churn", lambda value: value == "Yes")

    print("1. What do fiber customers who leave have in common?")
    print(f"{len(left):,} of {len(fiber):,} fiber customers left ({len(left) / len(fiber):.1%}).")
    print("Compared with fiber customers who stayed, those who left tended to be newer,")
    print("on month-to-month contracts, and without online security or tech support.")
    print("Among fiber customers who left vs. those who stayed:")
    measures = (
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("Customer for under 12 months", "tenure", "under 12 months"),
        ("No online security", "onlineSecurity", "No"),
        ("No tech support", "techSupport", "No"),
        ("Pays by electronic check", PAYMENT, "Electronic_check"),
    )
    for label, field, expected in measures:
        def has_trait(row):
            value = row[field]
            if value is None:
                return None
            return (tenure_band(int(value)) if field == "tenure" else value) == expected

        first, second = (summarize(group, has_trait, ".1%", mean) for group in (left, stayed))
        print(f"  {label}: {first} vs. {second}")
    first, second = (summarize(group, lambda row: row[MONTHLY], ",.2f") for group in (left, stayed))
    print(f"  Median monthly bill: ${first} vs. ${second}")

    print("\n2. Does payment method matter after accounting for the other recorded factors?")
    payment_comparison(rows)


if __name__ == "__main__":
    main()
