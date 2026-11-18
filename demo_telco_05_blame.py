"""Describe fiber churn and estimate adjusted payment-method differences."""

from math import sqrt
from statistics import mean, median, quantiles

from demo_telco_01_remember import DATA, display, read_customers


PAYMENT = "paymentMethod"
REFERENCE = "Bank_transfer_(automatic)"


def describe_fiber(rows):
    print("1. What do fiber customers who leave tend to have in common?")
    left, stayed = (
        [row for row in rows if row["internetService"] == "Fiber_optic" and row["churn"] == status]
        for status in ("Yes", "No")
    )
    print(f"{len(left):,} of {len(left) + len(stayed):,} fiber customers left "
          f"({len(left) / (len(left) + len(stayed)):.1%}).")
    print("Among fiber customers who left, compared with those who stayed:")
    for label, field, value in (
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("No online security", "onlineSecurity", "No"),
        ("No tech support", "techSupport", "No"),
        ("Pays by electronic check", PAYMENT, "Electronic_check"),
    ):
        shares = [mean(row[field] == value for row in group if row[field] is not None)
                  for group in (left, stayed)]
        print(f"  {label}: {shares[0]:.1%} vs. {shares[1]:.1%}")
    tenure = [median(int(row["tenure"]) for row in group if row["tenure"] is not None)
              for group in (left, stayed)]
    print(f"  Median time as a customer: {tenure[0]:g} vs. {tenure[1]:g} months")


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def residual(values, basis):
    for unit in basis:
        projection = dot(values, unit)
        values = [value - projection * entry for value, entry in zip(values, unit)]
    return values


def orthogonal_basis(columns):
    basis = []
    for column in columns:
        remaining = residual(column, basis)
        length = sqrt(dot(remaining, remaining))
        if length > 1e-8:  # Some service indicators duplicate other columns.
            basis.append([value / length for value in remaining])
    return basis


def adjust_payment(rows):
    fields = [field for field in rows[0] if field not in {"customerID", "churn", PAYMENT}]
    complete = [row for row in rows if all(row[field] is not None for field in (*fields, PAYMENT))]
    methods = sorted({row[PAYMENT] for row in complete} - {REFERENCE})
    payment_columns = [[int(row[PAYMENT] == method) for row in complete] for method in methods]
    controls = [[1] * len(complete)]
    for field in fields:
        values = [row[field] for row in complete]
        if field[0].isupper() or field == "tenure":
            # Allow the association to change slope at the quartiles.
            numbers = list(map(float, values))
            scale = max(map(abs, numbers)) or 1
            values = [number / scale for number in numbers]
            controls.append(values)
            for knot in sorted(set(quantiles(values, n=4))):
                controls.append([max(0, value - knot) for value in values])
        else:
            for level in sorted(set(values))[1:]:
                controls.append([int(value == level) for value in values])

    outcome = [int(row["churn"] == "Yes") for row in complete]
    baseline = orthogonal_basis(controls)
    payments = [residual(column, baseline) for column in payment_columns]
    errors = residual(residual(outcome, baseline), orthogonal_basis(payments))

    print("\n2. Does payment method affect churn after accounting for other customer details?")
    print(f"Using {len(complete):,} complete records across all internet service types, "
          "a regression estimated differences in churn after adjusting for every other recorded "
          "customer characteristic, including tenure, contract, services and charges. "
          "Customer IDs were excluded.")
    print("Differences are compared with automatic bank transfer. "
          "Ranges are approximate 95% confidence intervals.")
    clear_differences = []
    for index, (method, column) in enumerate(zip(methods, payments)):
        # Isolate this payment indicator from the controls and the other methods.
        isolated = residual(column, orthogonal_basis(payments[:index] + payments[index + 1:]))
        squared_length = dot(isolated, isolated)
        difference = dot(isolated, outcome) / squared_length
        se = sqrt(sum((value * error) ** 2 for value, error in zip(isolated, errors))) / squared_length
        if abs(difference) > 1.96 * se:
            direction = "higher" if difference > 0 else "lower"
            clear_differences.append(f"{display(method)} had {direction} churn")
        print(f"  {display(method)}: {100 * difference:+.1f} percentage points "
              f"({100 * (difference - 1.96 * se):+.1f} to {100 * (difference + 1.96 * se):+.1f})")
    if clear_differences:
        print(f"After adjustment, {', and '.join(clear_differences)} than automatic bank transfer.")
    print("These records can show an association. A test that randomly offers a payment "
          "switch would help determine whether changing how customers pay reduces churn.")


def main():
    rows = [row for _, row in read_customers(DATA) if row["churn"] in {"Yes", "No"}]
    describe_fiber(rows)
    adjust_payment(rows)


if __name__ == "__main__":
    main()
