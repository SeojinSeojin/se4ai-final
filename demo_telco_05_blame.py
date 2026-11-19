"""Describe fiber churn and estimate the adjusted payment-method association."""

from collections import Counter
from itertools import chain
from math import erfc, exp, log1p, pi, sqrt
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PAYMENTS = {
    "Bank_transfer_(automatic)": "Automatic bank transfer",
    "Credit_card_(automatic)": "Automatic credit card",
    "Electronic_check": "Electronic check",
    "Mailed_check": "Mailed check",
}


def load():
    source = ezr.csv(str(DATA))
    names = next(source)
    # The original header does not mark the unique customer ID as ignored.
    header = ["customerIDX" if name == "customerID" else name for name in names]
    return ezr.Tbl(chain([header], (
        [value if value != "" else "?" for value in row] for row in source
    )))


def describe_fiber(table, at):
    fiber = [row for row in table.rows if row[at["internetService"]] == "Fiber_optic"]
    left = [row for row in fiber if row[at["churn"]] == "Yes"]
    stayed = [row for row in fiber if row[at["churn"]] == "No"]
    print("What do fiber customers who leave tend to have in common?")
    print(f"  {len(left):,} of {len(fiber):,} fiber customers left ({len(left)/len(fiber):.1%}).")
    print(f"  Median time as a customer: {median(row[at['tenure']] for row in left):g} months for those")
    print(f"  who left versus {median(row[at['tenure']] for row in stayed):g} months for those who stayed.")
    print("  Share of those who left versus those who stayed:")
    for name, value, label in [
        ("contract", "Month_to_month", "Month-to-month contract"),
        ("techSupport", "No", "No tech support"),
        ("onlineSecurity", "No", "No online security"),
        ("paymentMethod", "Electronic_check", "Paid by electronic check"),
        ("paperlessBilling", "Yes", "Used paperless billing"),
    ]:
        shares = []
        for group in (left, stayed):
            counts = Counter(row[at[name]] for row in group if row[at[name]] != "?")
            shares.append(counts[value] / counts.total())
        print(f"    {label:<28} {shares[0]:5.1%} vs {shares[1]:5.1%}")


def design(table, rows, outcome, payment):
    # Encode symbolic values as categories, including the tenure labels.
    # Give continuous billing amounts piecewise-linear terms to allow curvature.
    encoders = []
    width = 1
    for index, column in table.cols.items():
        if index in (outcome, payment):
            continue
        values = [row[index] for row in rows]
        if isinstance(column, ezr.Sym) or len(set(values)) == 2:
            codes = {value: width + offset
                     for offset, value in enumerate(sorted(set(values))[1:])}
            encoders.append((index, lambda value, codes=codes:
                             [(codes[value], 1.0)] if value in codes else []))
            width += len(codes)
        else:
            summary = ezr.adds(values, ezr.Num())
            def encode(value, start=width, center=summary.mu, scale=summary.sd):
                z = (value - center) / scale
                return [(start, z), (start + 1, max(0, z + 0.5)),
                        (start + 2, max(0, z - 0.5))]
            encoders.append((index, encode))
            width += 3
    matrix = [[(0, 1.0)] + [
        term for index, encode in encoders for term in encode(row[index])
    ] for row in rows]
    return matrix, width


def probability(score):
    tail = exp(-abs(score))
    return 1 / (1 + tail) if score >= 0 else tail / (1 + tail)


def solve(matrix, rhs):
    """Solve a positive definite system by elimination and back substitution."""
    for i, row in enumerate(matrix):
        for j in range(i + 1, len(rhs)):
            factor = matrix[j][i] / row[i]
            if factor:
                for k in range(i + 1, len(rhs)):
                    matrix[j][k] -= factor * row[k]
                rhs[j] -= factor * rhs[i]
    for i in reversed(range(len(rhs))):
        rhs[i] = (rhs[i] - sum(matrix[i][j] * rhs[j]
                              for j in range(i + 1, len(rhs)))) / matrix[i][i]
    return rhs


def score_row(row, coefficients):
    return sum(coefficients[i] * value for i, value in row)


def fit(matrix, outcomes, initial):
    coefficients = initial[:]
    size = len(coefficients)

    def likelihood(beta):
        scores = (score_row(row, beta) for row in matrix)
        return sum(y * score - max(score, 0) - log1p(exp(-abs(score)))
                   for score, y in zip(scores, outcomes))

    ll = likelihood(coefficients)
    for _ in range(60):
        curvature = [[0.0] * size for _ in coefficients]
        gradient = [0.0] * size
        for row, y in zip(matrix, outcomes):
            p = probability(score_row(row, coefficients))
            weight = p * (1 - p)
            for position, (i, x) in enumerate(row):
                gradient[i] += x * (y - p)
                for j, z in row[:position + 1]:
                    curvature[i][j] += weight * x * z
        if max(map(abs, gradient)) < 1e-6:
            return coefficients, ll
        for i in range(size):
            # Stabilize the Newton step for redundant service indicators.
            # The likelihood and convergence criterion remain unpenalized.
            curvature[i][i] += 1e-6
            for j in range(i):
                curvature[j][i] = curvature[i][j]
        direction = solve(curvature, gradient)
        step = 1.0
        while step >= 1e-6:
            trial = [beta + step * delta for beta, delta in zip(coefficients, direction)]
            new_ll = likelihood(trial)
            if new_ll >= ll - 1e-10:
                coefficients, ll = trial, new_ll
                break
            step /= 2
        else:
            break
    raise RuntimeError("Churn model did not converge")


def adjust_payment(table, at):
    outcome, payment = at["churn"], at["paymentMethod"]
    rows = [row for row in table.rows if all(row[i] != "?" for i in table.cols)]
    outcomes = [row[outcome] == "Yes" for row in rows]
    matrix, width = design(table, rows, outcome, payment)
    baseline, *other_methods = PAYMENTS
    payment_codes = {method: width + i for i, method in enumerate(other_methods)}
    full_matrix = [
        terms if row[payment] == baseline else terms + [(payment_codes[row[payment]], 1.0)]
        for terms, row in zip(matrix, rows)
    ]
    reduced, reduced_ll = fit(matrix, outcomes, [0.0] * width)
    full, full_ll = fit(full_matrix, outcomes, reduced + [0.0] * len(other_methods))

    # Chi-square survival probability for the three added payment indicators.
    half_statistic = max(0, full_ll - reduced_ll)
    p_value = erfc(sqrt(half_statistic)) + 2 * sqrt(half_statistic / pi) * exp(-half_statistic)
    scores = [score_row(row, full) for row in matrix]
    rates = {
        method: sum(probability(score + (full[payment_codes[method]] if method != baseline else 0))
                    for score in scores) / len(scores)
        for method in PAYMENTS
    }
    print("\nDoes payment method matter after accounting for other recorded factors?")
    if p_value < 0.05:
        print("  Yes, payment method is associated with churn after adjustment.")
    else:
        print("  The adjusted analysis did not find clear evidence of a difference by payment method.")
    p_text = "p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}"
    print(f"  The comparison across all four methods gives {p_text}.")
    print("  Estimated churn rates when comparing the same mix of customers:")
    for method in sorted(rates, key=rates.get, reverse=True):
        print(f"    {PAYMENTS[method]:<28} {rates[method]:5.1%}")
    print("  The logistic model controls for all other recorded customer, service, plan, and billing")
    print(f"  fields. It uses {len(rows):,} customers and excludes {len(table.rows) - len(rows)} with missing data.")
    print("  These records cannot establish whether switching payment methods would reduce churn.")


def main():
    table = load()
    at = {name: i for i, name in enumerate(table.names)}
    describe_fiber(table, at)
    adjust_payment(table, at)


if __name__ == "__main__":
    main()
