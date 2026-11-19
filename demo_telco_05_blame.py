"""Describe fiber churn and estimate the adjusted payment-method association."""

from collections import Counter
from itertools import chain
from math import erfc, exp, log1p, pi, sqrt
from pathlib import Path

import ezr


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
REFERENCE = "Bank_transfer_(automatic)"
RIDGE = 0.01


def load_data():
    source = ezr.csv(str(DATA))
    names = next(source)
    # The file has no role suffix on its outcome or unique customer ID.
    names[names.index("customerID")] = "customerIDX"
    names[names.index("churn")] = "churn!"
    return ezr.Tbl(chain([names], ([v if v != "" else "?" for v in row]
                                   for row in source)))


def describe_fiber(table, names):
    fiber = [row for row in table.rows if row[names["internetService"]] == "Fiber_optic"
             and row[names["churn!"]] in ("Yes", "No")]
    left = [row for row in fiber if row[names["churn!"]] == "Yes"]
    stayed = [row for row in fiber if row[names["churn!"]] == "No"]
    print("What do fiber customers who leave have in common?")
    print(f"{len(left):,} of {len(fiber):,} fiber customers left ({len(left)/len(fiber):.1%}).")
    traits = [
        ("Month-to-month contract", "contract", lambda v: v == "Month_to_month"),
        ("Less than a year with the company", "tenure", lambda v: int(v) < 12),
        ("No online security", "onlineSecurity", lambda v: v == "No"),
        ("No tech support", "techSupport", lambda v: v == "No"),
        ("Pays by electronic check", "paymentMethod", lambda v: v == "Electronic_check"),
        ("Uses paperless billing", "paperlessBilling", lambda v: v == "Yes"),
    ]
    for label, name, test in traits:
        at = names[name]
        shares = []
        for group in (left, stayed):
            known = [row[at] for row in group if row[at] != "?"]
            shares.append(sum(test(value) for value in known) / len(known))
        print(f"  {label:<37} {shares[0]:5.1%} of leavers, {shares[1]:5.1%} of stayers")
    print("These traits overlap and can help prioritize limited retention outreach.")


def design(table, rows, outcome, payment):
    """Encode symbolic columns by level and numeric columns with linear splines."""
    encoded = [[] for _ in rows]
    offset = 1  # Intercept
    for col in table.cols.values():
        if col.at in (outcome, payment):
            continue
        values = [row[col.at] for row in rows]
        if isinstance(col, ezr.Sym):
            counts = Counter(values)
            baseline = counts.most_common(1)[0][0]
            levels = {v: offset + i for i, v in enumerate(v for v in counts if v != baseline)}
            for features, value in zip(encoded, values):
                if value in levels:
                    features.append((levels[value], 1))
            offset += len(levels)
        elif col.sd:
            ordered = sorted(values)
            knots = sorted({(ordered[len(ordered) * q // 4] - col.mu) / col.sd
                            for q in (1, 2, 3)})
            for features, value in zip(encoded, values):
                scaled = (value - col.mu) / col.sd
                features.append((offset, scaled))
                features.extend((offset + i, scaled - knot)
                                for i, knot in enumerate(knots, 1) if scaled > knot)
            offset += 1 + len(knots)
    return [[(0, 1), *features] for features in encoded], offset


def probability(score):
    return 1 / (1 + exp(-score)) if score >= 0 else exp(score) / (1 + exp(score))


def solve(matrix, rhs):
    """Solve a positive-definite system by elimination and back substitution."""
    size = len(rhs)
    for i in range(size):
        pivot = matrix[i][i]
        for j in range(i + 1, size):
            ratio = matrix[i][j] / pivot
            if ratio:
                for k in range(j, size):
                    matrix[j][k] -= ratio * matrix[i][k]
                rhs[j] -= ratio * rhs[i]
    for i in reversed(range(size)):
        rhs[i] = (rhs[i] - sum(matrix[i][j] * rhs[j] for j in range(i + 1, size))) / matrix[i][i]
    return rhs


def fit(features, outcomes, size):
    """Fit a lightly penalized logistic regression by Newton iteration."""
    beta = [0.0] * size

    def evaluate(coefficients):
        scores = [sum(coefficients[i] * v for i, v in row) for row in features]
        log_likelihood = sum(min(0, s if y else -s) - log1p(exp(-abs(s)))
                             for s, y in zip(scores, outcomes))
        return scores, log_likelihood - RIDGE / 2 * sum(b*b for b in coefficients[1:])

    for _ in range(60):
        scores, objective = evaluate(beta)
        gradient = [0.0] + [-RIDGE * b for b in beta[1:]]
        information = [[0.0] * size for _ in beta]
        for j in range(1, size):
            information[j][j] = RIDGE
        for row, y, score in zip(features, outcomes, scores):
            p = probability(score)
            weight = p * (1 - p)
            for start, (i, v) in enumerate(row):
                gradient[i] += v * (y - p)
                for j, w in row[start:]:
                    information[i][j] += weight * v * w
        for i in range(size):
            for j in range(i + 1, size):
                information[j][i] = information[i][j]
        step = solve(information, gradient)
        scale = 1.0
        while scale > 1e-8:
            candidate = [b + scale*d for b, d in zip(beta, step)]
            _, updated = evaluate(candidate)
            if updated >= objective - 1e-9:
                break
            scale /= 2
        else:
            raise RuntimeError("Payment model could not improve its fit.")
        if max(abs(scale*d) for d in step) < 1e-6:
            return candidate, updated
        beta = candidate
    raise RuntimeError("Payment model did not converge.")


def assess_payment(table, names):
    outcome, payment = names["churn!"], names["paymentMethod"]
    rows = [row for row in table.rows if row[outcome] in ("Yes", "No")
            and all(row[at] != "?" for at in table.cols)]
    outcomes = [row[outcome] == "Yes" for row in rows]
    counts = Counter(row[payment] for row in rows)
    methods = [REFERENCE, *sorted(counts.keys() - {REFERENCE})]
    features, size = design(table, rows, outcome, payment)
    columns = {method: i for i, method in enumerate(methods[1:], size)}
    with_payment = [x + ([(columns[row[payment]], 1)] if row[payment] in columns else [])
                    for x, row in zip(features, rows)]
    _, reduced = fit(features, outcomes, size)
    beta, full = fit(with_payment, outcomes, size + len(columns))
    # Approximate chi-square tail with three degrees of freedom.
    statistic = max(0, 2 * (full - reduced))
    p_value = erfc(sqrt(statistic / 2)) + sqrt(2 * statistic / pi) * exp(-statistic / 2)
    scores = [sum(beta[i] * v for i, v in x) for x in features]
    rates = {}
    for method in methods:
        shift = beta[columns[method]] if method in columns else 0
        rates[method] = sum(probability(score + shift) for score in scores) / len(scores)

    print("\nDoes payment method still matter after accounting for other recorded factors?")
    if p_value < 0.05:
        print("Yes. Customers with similar recorded characteristics had different churn rates by payment method.")
    else:
        print("The data do not show a clear difference in churn by payment method after adjustment.")
    print(f"Estimated churn if the same mix of {len(rows):,} customers used each method")
    for method, rate in sorted(rates.items(), key=lambda pair: -pair[1]):
        print(f"  {method.replace('_', ' '):<28} {rate:5.1%}")
    gap = 100 * (rates["Electronic_check"] - rates[REFERENCE])
    print(f"Electronic check versus automatic bank transfer: {gap:+.1f} percentage points.")
    print(f"Overall comparison across methods: approximate p-value {p_value:.2g}.")
    print("The model accounts for all other recorded customer characteristics, including "
          "tenure, contract, services, billing and charges.")
    if len(rows) < len(table.rows):
        print(f"The adjustment excluded {len(table.rows) - len(rows):,} incomplete records.")
    print("This is an observational comparison. A pilot could test whether encouraging "
          "automatic payments actually reduces churn.")


def main():
    table = load_data()
    names = {name: i for i, name in enumerate(table.names)}
    describe_fiber(table, names)
    assess_payment(table, names)


if __name__ == "__main__":
    main()
