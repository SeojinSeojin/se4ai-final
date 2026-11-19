"""Describe fiber churn and estimate adjusted churn by payment method."""

from itertools import chain
from math import erfc, exp, log1p, pi, sqrt
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PAYMENT = "paymentMethod"
LABELS = {
    "Electronic_check": "Electronic check",
    "Mailed_check": "Mailed check",
    "Bank_transfer_(automatic)": "Automatic bank transfer",
    "Credit_card_(automatic)": "Automatic credit card",
}


def profile_fiber(table, index):
    fiber = [row for row in table.rows if row[index["internetService"]] == "Fiber_optic"]
    left = [row for row in fiber if row[index["churn"]] == "Yes"]
    stayed = [row for row in fiber if row[index["churn"]] == "No"]
    print("1. What do fiber customers who leave have in common?")
    print(f"{len(left):,} of {len(left) + len(stayed):,} fiber customers left.")
    print("Among fiber customers                 Left   Stayed")
    for label, name, value in [
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("No online security", "onlineSecurity", "No"),
        ("No tech support", "techSupport", "No"),
        ("Pays by electronic check", PAYMENT, "Electronic_check"),
        ("Uses paperless billing", "paperlessBilling", "Yes"),
        ("Has no dependents", "dependents", "No"),
    ]:
        at = index[name]
        shares = [
            sum(row[at] == value for row in group)
            / sum(row[at] not in ("?", "") for row in group)
            for group in (left, stayed)
        ]
        print(f"  {label:33} {shares[0]:5.0%}   {shares[1]:5.0%}")
    months = [
        median(row[index["tenure"]] for row in group if row[index["tenure"]] not in ("?", ""))
        for group in (left, stayed)
    ]
    print(f"  {'Median months as a customer':33} {months[0]:5g}   {months[1]:5g}")


def design(rows, columns):
    """Encode numeric fields on a common scale and symbolic fields with indicators."""
    features = [[(0, 1.0)] for _ in rows]
    width = 1
    for col in columns:
        if isinstance(col, ezr.Num):
            if col.sd:
                for row, terms in zip(rows, features):
                    terms.append((width, (row[col.at] - col.mu) / col.sd))
                width += 1
        else:
            # Service availability already appears in the internet and phone fields.
            unavailable = {"No_internet_service", "No_phone_service"}
            values = [row[col.at] for row in rows]
            if col.txt == "tenure":
                # Pool the 11 zero-month accounts, none of which churned.
                values = [max(1, value) for value in values]
            levels = sorted(set(values) - unavailable)
            offsets = {value: width + i for i, value in enumerate(levels[1:])}
            for value, terms in zip(values, features):
                offset = offsets.get(value)
                if offset is not None:
                    terms.append((offset, 1.0))
            width += len(offsets)
    return features, width


def solve(matrix, rhs):
    """Solve the Newton system by elimination with partial pivoting."""
    size = len(rhs)
    for i in range(size):
        pivot = max(range(i, size), key=lambda j: abs(matrix[j][i]))
        matrix[i], matrix[pivot] = matrix[pivot], matrix[i]
        rhs[i], rhs[pivot] = rhs[pivot], rhs[i]
        for j in range(i + 1, size):
            factor = matrix[j][i] / matrix[i][i]
            for k in range(i + 1, size):
                matrix[j][k] -= factor * matrix[i][k]
            rhs[j] -= factor * rhs[i]
    answer = [0.0] * size
    for i in reversed(range(size)):
        answer[i] = (rhs[i] - sum(matrix[i][j] * answer[j] for j in range(i + 1, size))) / matrix[i][i]
    return answer


def logistic(score):
    tail = exp(-abs(score))
    return (1.0 if score >= 0 else tail) / (1.0 + tail)


def fit(features, outcomes, width):
    weights = [0.0] * width
    for _ in range(50):
        gradient = [0.0] * width
        information = [[0.0] * width for _ in weights]
        log_likelihood = 0.0
        for terms, outcome in zip(features, outcomes):
            score = sum(weights[i] * value for i, value in terms)
            prob = logistic(score)
            residual = outcome - prob
            variance = prob * (1 - prob)
            log_likelihood -= max(score, 0) - outcome * score + log1p(exp(-abs(score)))
            for k, (i, x) in enumerate(terms):
                gradient[i] += x * residual
                for j, z in terms[k:]:
                    information[i][j] += x * z * variance
        for i in range(width):
            for j in range(i):
                information[i][j] = information[j][i]
        if max(map(abs, gradient)) < 1e-6:
            return weights, log_likelihood
        step = solve(information, gradient)
        weights = [weight + delta for weight, delta in zip(weights, step)]
    raise RuntimeError("Churn model did not converge")


def compare_payments(table, index):
    columns = [col for col in table.cols.values() if col.txt not in (PAYMENT, "churn")]
    payment_at, churn_at = index[PAYMENT], index["churn"]
    required = [col.at for col in columns] + [payment_at, churn_at]
    rows = [row for row in table.rows if all(row[at] not in ("?", "") for at in required)]
    features, width = design(rows, columns)
    outcomes = [row[churn_at] == "Yes" for row in rows]
    methods = sorted(LABELS)
    offsets = {method: width + i for i, method in enumerate(methods[1:])}
    with_payment = [
        terms + ([(offsets[row[payment_at]], 1.0)] if row[payment_at] in offsets else [])
        for row, terms in zip(rows, features)
    ]
    _, baseline = fit(features, outcomes, width)
    weights, full = fit(with_payment, outcomes, width + len(offsets))
    # Upper tail of chi-square with three degrees of freedom (four methods).
    root = sqrt(max(0.0, full - baseline))
    p_value = erfc(root) + 2 * root * exp(-root * root) / sqrt(pi)
    scores = [sum(weights[i] * value for i, value in terms) for terms in features]
    rates = {}
    for method in methods:
        shift = weights[offsets[method]] if method in offsets else 0.0
        rates[method] = sum(logistic(score + shift) for score in scores) / len(scores)

    print("\n2. Does payment method matter after accounting for other customer details?")
    if p_value < 0.05:
        print("Yes. Payment method was associated with churn after adjustment.")
    else:
        print("The data did not show a clear association after adjustment.")
    print("Estimated churn rates using the same mix of customers for every method:")
    for method in sorted(methods, key=rates.get, reverse=True):
        print(f"  {LABELS[method]:27} {rates[method]:.1%}")
    print(f"The model used {len(rows):,} complete records and accounted for all other")
    print("recorded customer details except the customer ID. It used a separate")
    print("category for each month of tenure, grouping zero and one month together.")
    print(f"Overall payment comparison p = {p_value:.2g}.")
    print("These records cannot tell us whether changing how someone pays would keep them.")


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    index = {name: at for at, name in enumerate(header)}
    header[index["customerID"]] += "X"
    rows = ([value if value != "" else "?" for value in row] for row in source)
    table = ezr.Tbl(chain([header], rows))
    profile_fiber(table, index)
    compare_payments(table, index)


if __name__ == "__main__":
    main()
