"""Describe fiber churn and estimate the adjusted payment-method association."""

from math import exp, log1p, sqrt
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PAYMENT_LABELS = {
    "Electronic_check": "Electronic check",
    "Mailed_check": "Mailed check",
    "Bank_transfer_(automatic)": "Automatic bank transfer",
    "Credit_card_(automatic)": "Automatic credit card",
}
REFERENCE = "Bank_transfer_(automatic)"
RIDGE = 0.5


def describe_fiber(table, index):
    fiber = [row for row in table.rows if row[index["internetService"]] == "Fiber_optic"]
    left = ezr.clone(table, [row for row in fiber if row[index["churn"]] == "Yes"])
    stayed = ezr.clone(table, [row for row in fiber if row[index["churn"]] == "No"])
    print("1. What do fiber customers who left have in common?")
    print(f"{len(left.rows):,} of {len(fiber):,} fiber customers left "
          f"({len(left.rows) / len(fiber):.1%}).")
    traits = [
        ("contract", "Month_to_month", "Month-to-month contract"),
        ("techSupport", "No", "No tech support"),
        ("onlineSecurity", "No", "No online security"),
        ("onlineBackup", "No", "No online backup"),
        ("deviceProtection", "No", "No device protection"),
        ("paperlessBilling", "Yes", "Paperless billing"),
        ("paymentMethod", "Electronic_check", "Pays by electronic check"),
        ("dependents", "No", "No dependents"),
        ("partner", "No", "No partner"),
        ("streamingTV", "Yes", "Streams TV"),
        ("streamingMovies", "Yes", "Streams movies"),
    ]
    comparisons = []
    for name, value, label in traits:
        a, b = (group.cols[index[name]] for group in (left, stayed))
        p, q = a.has.get(value, 0) / a.n, b.has.get(value, 0) / b.n
        comparisons.append((p - q, label, p, q))
    print("Largest gaps among the traits compared (left vs. stayed):")
    for _, label, p, q in sorted(comparisons, reverse=True)[:5]:
        print(f"  {label:29} {p:6.1%} vs. {q:.1%}")

    def middle(group, name):
        return median(row[index[name]] for row in group.rows if row[index[name]] != "?")

    print(f"  Median time as a customer:  {middle(left, 'tenure'):g} vs. "
          f"{middle(stayed, 'tenure'):g} months.")
    print(f"  Median monthly bill:         ${middle(left, 'MonthlyCharges-'):.2f} vs. "
          f"${middle(stayed, 'MonthlyCharges-'):.2f}.")
    print("These are observed patterns among fiber customers.")


def design(table, index):
    """Encode categorical levels and curved numeric terms as sparse rows."""
    needed = [col for col in table.cols.values() if col.txt != "churn"]
    rows = [
        row for row in table.rows
        if row[index["churn"]] in ("Yes", "No")
        and all(row[col.at] != "?" for col in needed)
    ]
    predictors = ezr.clone(table, rows)
    encoded = [[(0, 1.0)] for _ in rows]
    size = 1
    payment_columns = {}
    payment_at = index["paymentMethod"]

    for source in needed:
        col = predictors.cols[source.at]
        if col.at == payment_at:
            for method in PAYMENT_LABELS:
                if method != REFERENCE:
                    payment_columns[method] = size
                    size += 1
            continue
        if isinstance(col, ezr.Num):
            if ezr.div(col) == 0:
                continue
            for row, features in zip(rows, encoded):
                z = (row[col.at] - ezr.mid(col)) / ezr.div(col)
                features.extend(((size, z), (size + 1, z * z)))
            size += 2
            continue

        # Service-availability levels are already encoded by the service columns.
        availability = {"No_phone_service", "No_internet_service"}
        baseline = "No" if availability.intersection(col.has) else ezr.mid(col)
        levels = {}
        for value in col.has:
            if value != baseline and value not in availability:
                levels[value] = size
                size += 1
        for row, features in zip(rows, encoded):
            if row[col.at] in levels:
                features.append((levels[row[col.at]], 1.0))

    # Insert observed payment and sort indices for the triangular matrix.
    observed = []
    for row, features in zip(rows, encoded):
        payment = payment_columns.get(row[payment_at])
        observed.append(sorted(features + ([(payment, 1.0)] if payment else [])))
    outcomes = [int(row[index["churn"]] == "Yes") for row in rows]
    return encoded, observed, outcomes, payment_columns, size


def probability(score):
    tail = exp(-abs(score))
    return 1 / (1 + tail) if score >= 0 else tail / (1 + tail)


def score_row(features, coefficients):
    return sum(coefficients[i] * value for i, value in features)


def factor(matrix):
    """Cholesky factorization of a positive-definite lower triangle."""
    lower = []
    for i, row in enumerate(matrix):
        result = []
        for j in range(i):
            cross = sum(result[k] * lower[j][k] for k in range(j))
            result.append((row[j] - cross) / lower[j][j])
        result.append(sqrt(row[i] - sum(value * value for value in result)))
        lower.append(result)
    return lower


def solve(lower, rhs):
    forward = []
    for i, row in enumerate(lower):
        forward.append((rhs[i] - sum(row[j] * forward[j] for j in range(i))) / row[i])
    result = [0.0] * len(rhs)
    for i in reversed(range(len(rhs))):
        cross = sum(lower[j][i] * result[j] for j in range(i + 1, len(rhs)))
        result[i] = (forward[i] - cross) / lower[i][i]
    return result


def fit(rows, outcomes, size):
    """Fit ridge logistic regression with backtracked Newton steps."""
    coefficients = [0.0] * size

    def loss(weights):
        penalty = RIDGE / 2 * sum(value * value for value in weights[1:])
        for features, y in zip(rows, outcomes):
            score = score_row(features, weights)
            penalty += max(score, 0) - y * score + log1p(exp(-abs(score)))
        return penalty

    current_loss = loss(coefficients)
    for _ in range(40):
        gradient = [0.0] + [-RIDGE * value for value in coefficients[1:]]
        information = [[0.0] * (i + 1) for i in range(size)]
        for i in range(1, size):
            information[i][i] = RIDGE
        for features, y in zip(rows, outcomes):
            p = probability(score_row(features, coefficients))
            for position, (i, value) in enumerate(features):
                gradient[i] += value * (y - p)
                weight = value * p * (1 - p)
                for j, other in features[:position + 1]:
                    information[i][j] += weight * other
        lower = factor(information)
        step = solve(lower, gradient)
        if max(map(abs, step)) < 1e-7:
            return coefficients, lower
        scale = 1.0
        while scale >= 1e-8:
            candidate = [value + scale * change for value, change in zip(coefficients, step)]
            candidate_loss = loss(candidate)
            if candidate_loss < current_loss:
                coefficients, current_loss = candidate, candidate_loss
                break
            scale /= 2
        else:
            raise RuntimeError("The churn model could not improve its fit.")
    raise RuntimeError("The churn model did not converge.")


def describe_payment(table, index):
    profiles, observed, outcomes, payment_columns, size = design(table, index)
    coefficients, lower = fit(observed, outcomes, size)
    scores = [score_row(profile, coefficients) for profile in profiles]
    raw = ezr.clone(table, [row for row in table.rows if row[index["churn"]] == "Yes"])
    all_payments = table.cols[index["paymentMethod"]].has
    churn_payments = raw.cols[index["paymentMethod"]].has
    print("\n2. Does payment method matter after accounting for other customer details?")
    print(f"Churn rates across all services ({len(scores):,} customers in the model):")
    print(f"  {'Payment method':29} {'Observed':>8} {'Adjusted':>8}")
    for method, label in PAYMENT_LABELS.items():
        offset = coefficients[payment_columns[method]] if method != REFERENCE else 0
        adjusted = sum(probability(score + offset) for score in scores) / len(scores)
        observed_rate = churn_payments.get(method, 0) / all_payments[method]
        print(f"  {label:29} {observed_rate:8.1%} {adjusted:8.1%}")

    print("Adjusted rates use the same customer profiles for every payment method,")
    print("accounting for demographics, tenure, services, contract, billing and charges.")
    comparison = payment_columns["Electronic_check"]
    unit = [0.0] * size
    unit[comparison] = 1.0
    margin = 1.96 * sqrt(solve(lower, unit)[comparison])
    effect = coefficients[comparison]
    low, high = exp(effect - margin), exp(effect + margin)
    print(f"Electronic check is associated with {exp(effect):.2f} times the churn odds")
    print(f"of automatic bank transfer for otherwise similar customers")
    print(f"(approximate 95% model interval {low:.2f}–{high:.2f}).")
    print("The data cannot establish whether changing how a customer pays would reduce churn.")


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    # Customer IDs identify individuals and carry no reusable customer attribute.
    header = [name + "X" if name == "customerID" else name for name in header]
    table = ezr.Tbl(iter_rows(header, source))
    index = {name: i for i, name in enumerate(table.names)}
    describe_fiber(table, index)
    describe_payment(table, index)


def iter_rows(header, source):
    yield header
    for row in source:
        yield ["?" if value == "" else value for value in row]


if __name__ == "__main__":
    main()
