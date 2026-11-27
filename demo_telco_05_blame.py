"""Describe fiber departures and estimate adjusted payment-method differences."""

from math import sqrt
from statistics import NormalDist, mean, stdev

from demo_marketing_05_blame import describe
from demo_telco_01_remember import DATA, SERVICES, display, load_customers


PAYMENT = "paymentMethod"


def indicator(field, value):
    def measure(row):
        return None if row[field] is None else row[field] == value

    return measure


def fiber_profile(customers):
    print("What do fiber customers who leave have in common?")
    fiber = [(row["churn"] == "Yes", row) for row in customers
             if row["internetService"] == "Fiber_optic"]
    print(f"{sum(left for left, _ in fiber):,} of {len(fiber):,} fiber customers left.")
    traits = (
        ("Month-to-month contract", indicator("contract", "Month_to_month"), ".0%"),
        ("Time as a customer (months)",
         lambda row: float(row["tenure"]) if row["tenure"] is not None else None, ".1f"),
        ("Monthly bill (dollars)", lambda row: row["MonthlyCharges-"], ".2f"),
        ("Paid by electronic check", indicator(PAYMENT, "Electronic_check"), ".0%"),
        ("Paperless billing", indicator("paperlessBilling", "Yes"), ".0%"),
        ("Has dependents", indicator("dependents", "Yes"), ".0%"),
        ("Has a partner", indicator("partner", "Yes"), ".0%"),
        ("Senior citizen", indicator("SeniorCitizen", 1), ".0%"),
    ) + tuple((f"Has {label.lower()}", indicator(field, "Yes"), ".0%")
              for field, label in SERVICES.items())
    print("The biggest differences between fiber customers who left and those who stayed:")
    describe(fiber, ("those who left", "those who stayed"), traits)


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def remove_projection(column, basis):
    """Remove effects already represented by the orthonormal basis."""
    for axis in basis:
        coefficient = dot(column, axis)
        column = [value - coefficient * weight for value, weight in zip(column, axis)]
    return column


def adjusted_payment(customers):
    print("\nDoes payment method still matter for otherwise similar customers?")
    if not customers:
        print("No customers have a recorded churn outcome.")
        return
    controls = [field for field in customers[0] if field not in
                {"customerID", "churn", PAYMENT}]
    rows = [row for row in customers
            if all(row[field] is not None for field in (*controls, PAYMENT))]
    methods = sorted({row[PAYMENT] for row in rows})
    if len(methods) < 2:
        print("Too few payment methods have complete records for comparison.")
        return

    # A linear probability model gives gaps directly in percentage points.
    # Include the intercept and drop redundant columns, such as overlapping service flags.
    basis = [[1 / sqrt(len(rows))] * len(rows)]
    for field in controls:
        values = [row[field] for row in rows]
        levels = sorted(set(values))
        if len(levels) <= 1:
            continue
        if field == "tenure" or field[0].isupper():
            numeric = list(map(float, values))
            center, scale = mean(numeric), stdev(numeric)
            scaled = [(value - center) / scale for value in numeric]
            columns = [scaled]
            if len(levels) > 2:
                columns.append([value ** 2 for value in scaled])
        else:
            columns = [[float(value == level) for value in values] for level in levels[1:]]
        for column in columns:
            residual = remove_projection(column, basis)
            length = sqrt(dot(residual, residual))
            if length > 1e-8:
                basis.append([value / length for value in residual])

    outcome = [float(row["churn"] == "Yes") for row in rows]
    outcome_residual = remove_projection(outcome, basis)
    groups = [row[PAYMENT] for row in rows]
    baseline = methods[0]
    estimates = []
    critical = NormalDist().inv_cdf(1 - 0.05 / (2 * (len(methods) - 1)))
    for method in methods[1:]:
        # Isolate this method after accounting for the other payment methods.
        comparison_basis = basis.copy()
        for other in methods[1:]:
            if other != method:
                residual = remove_projection(
                    [float(group == other) for group in groups], comparison_basis)
                length = sqrt(dot(residual, residual))
                if length > 1e-8:
                    comparison_basis.append([value / length for value in residual])
        residual = remove_projection(
            [float(group == method) for group in groups], comparison_basis)
        squared_length = dot(residual, residual)
        if squared_length <= 1e-16:
            continue
        gap = dot(residual, outcome_residual) / squared_length
        errors = remove_projection(outcome_residual, comparison_basis[len(basis):])
        variance = sum((weight * (error - gap * weight)) ** 2
                       for weight, error in zip(residual, errors)) / squared_length ** 2
        estimates.append((method, gap, critical * sqrt(variance)))

    print(f"Using {len(rows):,} of {len(customers):,} customers, the model accounts for "
          "every recorded customer trait, service, contract and billing field, except "
          "customer ID. It allows curved relationships for tenure and charges.")
    if any(abs(gap) > margin for _, gap, margin in estimates):
        print("Yes, some payment methods were associated with different churn rates "
              "after adjustment.")
    else:
        print("The comparisons did not establish a difference from the reference method.")
    print(f"Estimated churn gaps compared with {display(baseline).lower()} "
          "(percentage points, with 95% confidence ranges allowing for multiple comparisons)")
    for method, gap, margin in estimates:
        print(f"  {display(method)}  {gap * 100:+.1f} "
              f"({(gap - margin) * 100:+.1f} to {(gap + margin) * 100:+.1f})")
    print("These records cannot tell us whether switching payment methods would reduce churn.")


def main():
    customers = [row for _, row in load_customers(DATA) if row["churn"] in ("Yes", "No")]
    fiber_profile(customers)
    adjusted_payment(customers)


if __name__ == "__main__":
    main()
