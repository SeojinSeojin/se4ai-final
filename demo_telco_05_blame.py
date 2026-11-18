"""Profile fiber churn and estimate adjusted payment-method differences."""

from collections import Counter
from math import sqrt, sumprod
from pathlib import Path
from statistics import median

import ezr
from demo_telco_01_remember import readable
from demo_telco_03_remember import report_rate


def fiber_profile(columns):
    print("What do fiber customers who leave tend to have in common?")
    fiber = [i for i, service in enumerate(columns["internetService"])
             if service == "Fiber_optic"]
    report_rate("Fiber customers", Counter(columns["churn"][i] for i in fiber))
    groups = [[i for i in fiber if columns["churn"][i] == status]
              for status in ("Yes", "No")]

    print("  Fiber customers who left compared with those who stayed")
    for field, label, value in (
        ("contract", "On a month-to-month contract", "Month_to_month"),
        ("techSupport", "Had no tech support", "No"),
        ("onlineSecurity", "Had no online security", "No"),
        ("paymentMethod", "Paid by electronic check", "Electronic_check"),
        ("tenure", "Median time with the company", None),
    ):
        answers = [[columns[field][i] for i in group if columns[field][i] != "?"]
                   for group in groups]
        first, second = (f"{median(group):g} months" if value is None else
                         f"{group.count(value) / len(group):.1%}" for group in answers)
        print(f"    {label} — {first} vs. {second}")


def residual(vector, basis):
    for unit in basis:
        projection = sumprod(vector, unit)
        vector = [value - projection * direction for value, direction in zip(vector, unit)]
    return vector


def orthogonal_basis(vectors):
    # Modified Gram-Schmidt also drops redundant service indicators.
    basis = []
    for vector in vectors:
        remainder = residual(vector, basis)
        length = sqrt(sumprod(remainder, remainder))
        if length > 1e-7:
            basis.append([value / length for value in remainder])
    return basis


def payment_comparison(source):
    print("\nDoes payment method still matter after accounting for other customer details?")
    payment = source.names.index("paymentMethod")
    churn = source.names.index("churn")
    controls = [col for i, col in source.cols.items()
                if i not in (payment, churn) and col.txt != "customerID"]
    fields = [col.at for col in controls] + [payment]
    rows = [row for row in source.rows if row[churn] in ("Yes", "No")
            and all(row[i] not in ("?", "") for i in fields)]

    predictors = [[1.0] * len(rows)]
    for col in controls:
        values = [row[col.at] for row in rows]
        if isinstance(col, ezr.Num):
            predictors.append(values)
        else:
            predictors.extend([value == level for value in values]
                              for level in sorted(set(values))[1:])

    basis = orthogonal_basis(predictors)
    reference = "Electronic_check"
    methods = sorted({row[payment] for row in rows} - {reference})
    indicators = [residual([row[payment] == method for row in rows], basis)
                  for method in methods]
    outcome = [row[churn] == "Yes" for row in rows]
    unexplained = residual(residual(outcome, basis), orthogonal_basis(indicators))
    print(f"  A linear regression on {len(rows):,} complete customer records accounts "
          "for every other recorded customer characteristic, including tenure, "
          "contract, services and both charge amounts.")
    print("  Estimated churn differences compared with electronic check")
    all_lower = True
    for i, method in enumerate(methods):
        other_methods = orthogonal_basis(indicators[:i] + indicators[i + 1:])
        indicator = residual(indicators[i], other_methods)
        variation = sumprod(indicator, indicator)
        difference = sumprod(indicator, outcome) / variation
        # Heteroskedasticity-robust standard error for the payment coefficient.
        margin = 1.96 * sqrt(sum((x * error) ** 2
                                 for x, error in zip(indicator, unexplained))) / variation
        low, high = difference - margin, difference + margin
        all_lower = all_lower and high < 0
        print(f"    {readable(method).capitalize()} — {100 * difference:+.1f} percentage "
              f"points (95% confidence interval {100 * low:+.1f} to {100 * high:+.1f})")
    if all_lower:
        print("  Electronic check was associated with higher churn than each of the "
              "other three methods after adjustment.")
    print("  Whether changing how customers pay would reduce churn remains unknown.")


def main():
    path = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    columns = dict(zip(source.names, zip(*source.rows)))
    fiber_profile(columns)
    payment_comparison(source)


if __name__ == "__main__":
    main()
