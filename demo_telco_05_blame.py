"""Compare fiber customers and estimate the adjusted payment-method association."""

from itertools import chain
from math import erfc, exp, log1p, pi, sqrt
from pathlib import Path
from statistics import median, quantiles

import ezr


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PAYMENT_LABELS = {
    "Electronic_check": "Electronic check",
    "Mailed_check": "Mailed check",
    "Bank_transfer_(automatic)": "Automatic bank transfer",
    "Credit_card_(automatic)": "Automatic credit card",
}


def fiber_profile(rows, index):
    fiber = [row for row in rows if row[index["internetService"]] == "Fiber_optic"]
    left = [row for row in fiber if row[index["churn"]] == "Yes"]
    stayed = [row for row in fiber if row[index["churn"]] == "No"]
    print("1. What do fiber customers who leave have in common?")
    print(f"   {len(left):,} of {len(left) + len(stayed):,} fiber customers left "
          f"({len(left) / (len(left) + len(stayed)):.1%}).")
    print("   Short tenure and month-to-month contracts stand out.")
    for label, column, value in [
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("No online security", "onlineSecurity", "No"),
        ("No tech support", "techSupport", "No"),
        ("Pays by electronic check", "paymentMethod", "Electronic_check"),
    ]:
        at = index[column]
        shares = []
        for group in (left, stayed):
            known = [row[at] for row in group if row[at] != "?"]
            shares.append(known.count(value) / len(known))
        print(f"   {label}: {shares[0]:.0%} of those who left vs. "
              f"{shares[1]:.0%} of those who stayed.")
    at = index["tenure"]
    months = [median(float(row[at]) for row in group if row[at] != "?")
              for group in (left, stayed)]
    print(f"   Median tenure: {months[0]:g} months for those who left vs. "
          f"{months[1]:g} months for those who stayed.")


def controls(table, rows, excluded):
    """Encode controls once, including bends in continuous relationships."""
    encoded = [[1.0] for _ in rows]
    for col in table.cols.values():
        if col.txt in excluded:
            continue
        at = col.at
        values = [row[at] for row in rows]
        if isinstance(col, ezr.Num) or col.txt == "tenure":
            # Tenure is labeled symbolic in this file but measures elapsed months.
            known = [float(value) for value in values if value != "?"]
            center = median(known)
            scale = max(known) - min(known) or 1
            knots = sorted(set(quantiles(known, n=4))) if len(set(known)) > 2 else []
            for features, value in zip(encoded, values):
                number = center if value == "?" else float(value)
                features.append((number - center) / scale)
                features.extend(max(0, number - knot) / scale for knot in knots)
                if len(known) < len(values):
                    features.append(float(value == "?"))
        else:
            levels = sorted(set(values), key=str)[1:]
            for features, value in zip(encoded, values):
                features.extend(float(value == level) for level in levels)
    return encoded


def solve(matrix, rhs):
    """Solve the positive-definite Newton system by Cholesky decomposition."""
    size = len(rhs)
    lower = [[0.0] * size for _ in rhs]
    for i in range(size):
        for j in range(i + 1):
            residual = matrix[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            lower[i][j] = sqrt(residual) if i == j else residual / lower[j][j]
    forward = []
    for i in range(size):
        forward.append((rhs[i] - sum(lower[i][j] * forward[j] for j in range(i)))
                       / lower[i][i])
    result = [0.0] * size
    for i in reversed(range(size)):
        result[i] = (forward[i] - sum(lower[j][i] * result[j]
                                      for j in range(i + 1, size))) / lower[i][i]
    return result


def sigmoid(score):
    tail = exp(-abs(score))
    return 1 / (1 + tail) if score >= 0 else tail / (1 + tail)


def fit(design, outcomes):
    """Fit logistic regression with tiny ridge stabilization for aliased controls."""
    size = len(design[0])
    sparse = [[(i, value) for i, value in enumerate(row) if value] for row in design]
    beta = [0.0] * size
    ridge = 0.001

    def likelihood(coefficients):
        total = 0.0
        for row, outcome in zip(sparse, outcomes):
            score = sum(coefficients[i] * value for i, value in row)
            loss = max(score, 0) - outcome * score + log1p(exp(-abs(score)))
            total -= loss
        return total

    def penalized(coefficients, log_likelihood):
        return log_likelihood - ridge / 2 * sum(b * b for b in coefficients[1:])

    current = likelihood(beta)
    for _ in range(80):
        gradient = [0.0] + [-ridge * b for b in beta[1:]]
        matrix = [[0.0] * size for _ in beta]
        for i in range(1, size):
            matrix[i][i] = ridge
        for row, outcome in zip(sparse, outcomes):
            p = sigmoid(sum(beta[i] * value for i, value in row))
            weight = p * (1 - p)
            for offset, (i, value) in enumerate(row):
                gradient[i] += value * (outcome - p)
                for j, other in row[:offset + 1]:
                    matrix[i][j] += weight * value * other
        step = solve(matrix, gradient)
        if max(abs(value) for value in step) < 1e-6:
            return beta, current
        fraction = 1.0
        while fraction >= 2 ** -24:
            candidate = [b + fraction * d for b, d in zip(beta, step)]
            proposed = likelihood(candidate)
            if penalized(candidate, proposed) >= penalized(beta, current):
                beta, current = candidate, proposed
                break
            fraction /= 2
        else:
            raise RuntimeError("Could not improve the churn model")
    raise RuntimeError("The churn model did not converge")


def payment_analysis(table, rows, index):
    at = index["paymentMethod"]
    rows = [row for row in rows if row[at] != "?"]
    payment = [row[at] for row in rows]
    methods = sorted(set(payment))
    outcomes = [int(row[index["churn"]] == "Yes") for row in rows]
    base = controls(table, rows, {"customerID", "churn", "paymentMethod"})
    full = [features + [float(method == level) for level in methods[1:]]
            for features, method in zip(base, payment)]
    _, base_ll = fit(base, outcomes)
    beta, full_ll = fit(full, outcomes)

    # Approximate likelihood-ratio test, with three extra payment indicators.
    statistic = max(0, 2 * (full_ll - base_ll))
    root = sqrt(statistic / 2)
    p_value = erfc(root) + 2 * root * exp(-root * root) / sqrt(pi)
    offsets = dict(zip(methods, [0.0] + beta[len(base[0]):]))
    scores = [sum(b * value for b, value in zip(beta, row)) for row in base]
    adjusted = {method: sum(sigmoid(score + offsets[method]) for score in scores)
                / len(scores) for method in methods}

    print("\n2. Does payment method still matter after accounting for other factors?")
    if p_value < 0.05:
        print("   Yes. Payment method was associated with churn after adjustment "
              f"(overall p = {p_value:.2g}).")
    else:
        print("   The data did not show a clear adjusted association "
              f"(overall p = {p_value:.2g}).")
    print(f"   Estimated churn using the same mix of {len(rows):,} customers for each method:")
    for method in sorted(methods, key=adjusted.get, reverse=True):
        print(f"   {PAYMENT_LABELS[method]}: {adjusted[method]:.1%}")
    print("   The model accounts for all other recorded customer characteristics,")
    print("   including contract, tenure, services and charges. Customer IDs are excluded.")
    print("   These estimates describe an association. A payment switch could have")
    print("   a different effect because customers choose how they pay.")


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    cleaned = (["?" if cell == "" else cell for cell in row] for row in source)
    table = ezr.Tbl(chain([header], cleaned))
    index = {name: at for at, name in enumerate(header)}
    rows = [row for row in table.rows if row[index["churn"]] in {"Yes", "No"}]
    fiber_profile(rows, index)
    payment_analysis(table, rows, index)


if __name__ == "__main__":
    main()
