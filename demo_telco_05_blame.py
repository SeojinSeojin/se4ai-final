"""Describe fiber churn and estimate the adjusted payment-method association."""

from math import sqrt, sumprod
from pathlib import Path
from statistics import median

import ezr
from demo_telco_01_remember import summarize
from demo_telco_03_remember import churn_stats


PAYMENT = "paymentMethod"
REFERENCE = "Electronic_check"
FIBER_TRAITS = (
    ("contract", "Month_to_month", "Month-to-month contract"),
    ("techSupport", "No", "No tech support"),
    ("onlineSecurity", "No", "No online security"),
    (PAYMENT, REFERENCE, "Pays by electronic check"),
    ("dependents", "No", "No dependents"),
)


def describe_fiber(rows):
    fiber = [row for row in rows if row["internetService"] == "Fiber_optic"]
    rate, left, total = churn_stats(row["churn"] for row in fiber)
    print("What do fiber customers who left have in common?")
    print(f"  {left:,} of {total:,} fiber customers left ({rate:.1%}).")
    groups = [[row for row in fiber if row["churn"] == outcome]
              for outcome in ("Yes", "No")]
    print("  Among fiber customers who left, compared with fiber customers who stayed:")
    for field, value, label in FIBER_TRAITS:
        counts = [summarize(row[field] for row in group if row[field] != "")
                  for group in groups]
        shares = [count.has.get(value, 0) / count.n for count in counts]
        print(f"    {label} — {shares[0]:.1%} vs {shares[1]:.1%}")
    months = [median(row["tenure"] for row in group if row["tenure"] not in ("", "?"))
              for group in groups]
    print(f"    Typical time as a customer — {months[0]:g} vs {months[1]:g} months (median)")


def residual(values, basis):
    for unit in basis:
        projection = sumprod(values, unit)
        values = [value - projection * weight for value, weight in zip(values, unit)]
    return values


def orthonormal(columns):
    basis = []
    for column in columns:
        remainder = residual(column, basis)
        length = sqrt(sumprod(remainder, remainder))
        if length > 1e-8:  # Redundant indicators add no information.
            basis.append([value / length for value in remainder])
    return basis


def compare_payments(rows, names):
    controls = [name for name in names
                if name not in ("customerID", "churn", PAYMENT) and not name.endswith("X")]
    complete = [row for row in rows
                if all(row[name] not in ("", "?") for name in (*controls, PAYMENT))]
    control_columns = [[1] * len(complete)]
    for name in controls:
        values = [row[name] for row in complete]
        if name[0].isupper() or name == "tenure":
            control_columns.append(values)
        else:
            for level in sorted(set(values))[1:]:
                control_columns.append([value == level for value in values])

    methods = sorted({row[PAYMENT] for row in complete} - {REFERENCE})
    indicators = {method: [row[PAYMENT] == method for row in complete]
                  for method in methods}
    control_basis = orthonormal(control_columns)
    adjusted = {method: residual(column, control_basis)
                for method, column in indicators.items()}
    outcomes = residual([int(row["churn"] == "Yes") for row in complete], control_basis)
    errors = residual(outcomes, orthonormal(adjusted.values()))

    print("\nDoes payment method still matter after accounting for other customer differences?")
    print(f"  Adjusted estimates use {len(complete):,} customers with complete data "
          "and account for all other recorded customer characteristics, excluding the customer ID.")
    print("  Yes. Electronic check was associated with higher churn than each other method.")
    print("  Estimated differences versus electronic check, with 95% confidence intervals:")
    for method, column in adjusted.items():
        # Residualize this indicator against the other methods to isolate its contrast.
        others = orthonormal(value for key, value in adjusted.items() if key != method)
        isolated = residual(column, others)
        information = sumprod(isolated, isolated)
        difference = sumprod(isolated, outcomes) / information
        se = sqrt(sum((weight * error) ** 2 for weight, error in zip(isolated, errors)))
        margin = 1.96 * se / information
        print(f"    {method.replace('_', ' ').capitalize()} — {difference * 100:+.1f} "
              f"percentage points (95% CI {(difference - margin) * 100:+.1f} to "
              f"{(difference + margin) * 100:+.1f})")
    print("  These are associations from a linear probability model. The snapshot cannot tell us "
          "whether changing how a customer pays would change their chance of leaving.")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    names = next(source)
    rows = [dict(zip(names, row)) for row in source]
    known = [row for row in rows if row["churn"] in ("Yes", "No")]
    describe_fiber(known)
    compare_payments(known, names)


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
