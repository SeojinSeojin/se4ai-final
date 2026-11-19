"""Profile fiber churn and estimate adjusted differences by payment method."""

from math import sqrt, sumprod
from statistics import mean, median

import ezr
from demo_marketing_02_guess import fit
from demo_telco_01_remember import readable
from demo_telco_03_remember import DATA, churn_summary


def fiber_profile(names, rows):
    fiber = names.index("internetService")
    churn = names.index("churn")
    left, stayed = ([row for row in rows if row[fiber] == "Fiber_optic"
                     and row[churn] == status] for status in ("Yes", "No"))
    print("What do fiber customers who leave tend to have in common?")
    print(f"  Among fiber customers, {churn_summary(len(left), len(left) + len(stayed))}.")
    print("  Share among fiber customers who left vs. those who stayed:")
    for field, value, label in (
        ("contract", "Month_to_month", "Month-to-month contract"),
        ("onlineSecurity", "No", "No online security"),
        ("techSupport", "No", "No tech support"),
        ("paymentMethod", "Electronic_check", "Paid by electronic check"),
    ):
        at = names.index(field)
        a, b = (mean(row[at] == value for row in group if row[at] != "?")
                for group in (left, stayed))
        print(f"    {label} — {a:.1%} vs. {b:.1%}")
    at = names.index("tenure")
    a, b = (median(row[at] for row in group if row[at] != "?") for group in (left, stayed))
    print(f"    Median time as a customer — {a:g} vs. {b:g} months")


def residual(values, direction):
    weight = sumprod(values, direction)
    return [value - weight * component for value, component in zip(values, direction)]


def coefficients(columns, outcome):
    """Fit least squares by orthogonalizing columns and dropping redundant ones."""
    basis = []
    for index, column in enumerate(columns):
        remaining = column
        for _, _, direction, _ in basis:
            remaining = residual(remaining, direction)
        length = sqrt(sumprod(remaining, remaining))
        if length > 1e-8:
            basis.append((index, column, [value / length for value in remaining], length))

    result = [0.0] * len(columns)
    for index, column, direction, length in reversed(basis):
        weight = sumprod(outcome, direction) / length
        result[index] = weight
        outcome = [y - weight * x for x, y in zip(column, outcome)]
    return result


def payment_comparison(names, rows):
    payment = "paymentMethod"
    # Tenure is recorded in months, despite the lowercase source header.
    names = ["Tenure" if name == "tenure" else name for name in names]
    controls = [name for name in names
                if name not in ("customerID", "churn", payment) and not name.endswith("X")]
    fields = (*controls, payment, "churn")
    positions = [names.index(name) for name in fields]
    complete = [row for row in rows if all(row[at] not in ("?", "") for at in positions)]
    model = fit(names, complete, fields, ())
    columns = [[1] * len(complete)]
    for col in (model.cols[at] for at in range(len(controls))):
        if isinstance(col, ezr.Num):
            if col.sd:
                columns.append([(row[col.at] - col.mu) / col.sd for row in model.rows])
        else:
            columns.extend([row[col.at] == level for row in model.rows]
                           for level in sorted(col.has)[1:])

    by_method = model.cols[len(controls)]
    methods = sorted(by_method.has)
    indicators = [[row[by_method.at] == method for row in model.rows] for method in methods]
    outcome = [row[-1] == "Yes" for row in model.rows]
    weights = coefficients(columns + indicators[1:], outcome)
    effects = [0.0, *weights[len(columns):]]
    adjusted_baseline = mean(outcome) - sum(
        effect * mean(column) for effect, column in zip(effects, indicators)
    )

    print("\nDoes payment method still matter after accounting for other customer details?")
    print(f"  Payment method still shows an association with churn. A regression on "
          f"{len(complete):,} complete records holds the other recorded customer details fixed, "
          "including contract, tenure, services and charges.")
    print("  Observed rates and estimates using the same customer mix for each payment method:")
    for method, column, effect in zip(methods, indicators, effects):
        raw = sum(y and uses_method for y, uses_method in zip(outcome, column)) / sum(column)
        print(f"    {readable(method)} — {raw:.1%} observed, "
              f"{adjusted_baseline + effect:.1%} adjusted")
    highest = max(range(len(methods)), key=effects.__getitem__)
    gaps = [100 * (effects[highest] - effect)
            for at, effect in enumerate(effects) if at != highest]
    print(f"  {readable(methods[highest]).capitalize()} had the highest adjusted rate, "
          f"about {min(gaps):.1f} to {max(gaps):.1f} percentage points above the other methods.")
    print("  These historical records cannot tell us whether changing how someone pays "
          "would make them more likely to stay.")


def main():
    source = ezr.csv(DATA)
    names = next(source)
    churn = names.index("churn")
    rows = [row for row in source if row[churn] in ("Yes", "No")]
    fiber_profile(names, rows)
    payment_comparison(names, rows)


if __name__ == "__main__":
    main()
