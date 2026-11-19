"""Describe fiber churn and estimate the adjusted payment-method association."""

import csv
import math
from collections import Counter
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
REFERENCE = "Bank_transfer_(automatic)"
PAYMENT = "paymentMethod"
OUTCOME = "churn"
# A tiny penalty stabilizes the fit when columns encode the same information.
RIDGE = 0.0001


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = [
            name for name in reader.fieldnames
            if not name.endswith("X") and name != "customerID"
        ]
        customers = []
        for row in reader:
            customer = {}
            for name in columns:
                value = row[name].strip()
                if value in {"?", ""}:
                    customer[name] = None
                else:
                    customer[name] = float(value) if name[0].isupper() else value
            if customer[OUTCOME] in {"Yes", "No"}:
                customers.append(customer)
    return columns, customers


def describe_fiber(customers):
    fiber = [row for row in customers if row["internetService"] == "Fiber_optic"]
    left = [row for row in fiber if row[OUTCOME] == "Yes"]
    stayed = [row for row in fiber if row[OUTCOME] == "No"]
    print("1. What do fiber customers who leave have in common?")
    print(f"   {len(left):,} of {len(fiber):,} fiber customers left ({len(left)/len(fiber):.1%}).")
    profiles = [
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("No online security", "onlineSecurity", "No"),
        ("No tech support", "techSupport", "No"),
        ("Paperless billing", "paperlessBilling", "Yes"),
        ("Pays by electronic check", PAYMENT, "Electronic_check"),
    ]
    print("   Among fiber customers who left, compared with those who stayed:")
    for label, column, value in profiles:
        left_rate, stayed_rate = (
            proportion(group, column, value) for group in (left, stayed)
        )
        print(f"   - {label}: {left_rate:.1%} vs. {stayed_rate:.1%}")
    left_tenure, stayed_tenure = (
        median(int(row["tenure"]) for row in group if row["tenure"] is not None)
        for group in (left, stayed)
    )
    print(f"   - Typical time as a customer (median): {left_tenure:g} vs. {stayed_tenure:g} months")
    print("   These patterns describe groups and can overlap.")


def proportion(group, column, value):
    observed = [row[column] for row in group if row[column] is not None]
    return observed.count(value) / len(observed)


def design(columns, customers):
    """Build sparse predictor rows, with payment indicators placed last."""
    specifications = []
    width = 1
    for name in columns:
        if name in {OUTCOME, PAYMENT}:
            continue
        values = [row[name] for row in customers]
        if name[0].isupper():
            observed = sorted(value for value in values if value is not None)
            # Binary numeric fields such as SeniorCitizen can use indicator coding.
            if len(set(observed)) > 2:
                middle = observed[len(observed) // 2]
                scale = observed[-1] - observed[0]
                knots = [observed[len(observed) * k // 4] for k in (1, 2, 3)]
                specifications.append((name, width, (middle, scale, knots), None))
                width += 5  # Linear term, three changes in slope, missing flag.
                continue
        counts = Counter(values)
        levels = {value: width + index for index, (value, _) in
                  enumerate(counts.most_common()[1:])}
        specifications.append((name, width, None, levels))
        width += len(levels)

    baselines = []
    for customer in customers:
        entries = [(0, 1.0)]
        for name, start, numeric, levels in specifications:
            value = customer[name]
            if numeric is None:
                if value in levels:
                    entries.append((levels[value], 1.0))
            elif value is None:
                entries.append((start + 4, 1.0))
            else:
                middle, scale, knots = numeric
                entries.append((start, (value - middle) / scale))
                entries.extend(
                    (start + offset, (value - knot) / scale)
                    for offset, knot in enumerate(knots, 1) if value > knot
                )
        baselines.append(entries)
    return baselines, width


def sigmoid(score):
    if score >= 0:
        return 1 / (1 + math.exp(-score))
    exp_score = math.exp(score)
    return exp_score / (1 + exp_score)


def solve(matrix, vector):
    """Solve a positive definite system by Cholesky factorization."""
    size = len(vector)
    for i in range(size):
        for j in range(i + 1):
            value = matrix[i][j] - sum(matrix[i][k] * matrix[j][k] for k in range(j))
            matrix[i][j] = math.sqrt(value) if i == j else value / matrix[j][j]
    forward = []
    for i in range(size):
        value = vector[i] - sum(matrix[i][j] * forward[j] for j in range(i))
        forward.append(value / matrix[i][i])
    result = [0.0] * size
    for i in reversed(range(size)):
        value = forward[i] - sum(matrix[j][i] * result[j] for j in range(i + 1, size))
        result[i] = value / matrix[i][i]
    return result


def log_likelihood(rows, outcomes, coefficients):
    total = 0.0
    for row, outcome in zip(rows, outcomes):
        score = sum(coefficients[j] * value for j, value in row)
        signed = score if outcome else -score
        total -= max(0, -signed) + math.log1p(math.exp(-abs(signed)))
    return total


def fit(rows, outcomes, width):
    coefficients = [0.0] * width

    def objective(candidate):
        penalty = RIDGE * sum(value * value for value in candidate[1:]) / 2
        return log_likelihood(rows, outcomes, candidate) - penalty

    current = objective(coefficients)
    for _ in range(60):
        gradient = [0.0] + [-RIDGE * value for value in coefficients[1:]]
        matrix = [[0.0] * width for _ in range(width)]
        for i in range(1, width):
            matrix[i][i] = RIDGE
        for row, outcome in zip(rows, outcomes):
            probability = sigmoid(sum(coefficients[i] * value for i, value in row))
            residual = outcome - probability
            weight = probability * (1 - probability)
            for index, (i, value) in enumerate(row):
                gradient[i] += value * residual
                weighted = weight * value
                for k in range(index + 1):
                    j, other = row[k]
                    matrix[i][j] += weighted * other
        step = solve(matrix, gradient)
        fraction = 1.0
        while fraction >= 1e-8:
            candidate = [value + fraction * delta for value, delta in zip(coefficients, step)]
            updated = objective(candidate)
            if updated >= current - 1e-9:
                break
            fraction /= 2
        if fraction < 1e-8:
            raise RuntimeError("Could not improve the churn model fit")
        coefficients = candidate
        if updated - current < 1e-8:
            return coefficients, log_likelihood(rows, outcomes, coefficients)
        current = updated
    raise RuntimeError("The churn model did not converge")


def compare_payment(columns, customers):
    customers = [row for row in customers if row[PAYMENT] is not None]
    outcomes = [row[OUTCOME] == "Yes" for row in customers]
    methods = [REFERENCE] + sorted({row[PAYMENT] for row in customers} - {REFERENCE})
    baseline, width = design(columns, customers)
    payment_columns = {method: width + i for i, method in enumerate(methods[1:])}
    combined = [
        entries + ([(payment_columns[row[PAYMENT]], 1.0)] if row[PAYMENT] != REFERENCE else [])
        for entries, row in zip(baseline, customers)
    ]
    _, reduced_ll = fit(baseline, outcomes, width)
    coefficients, full_ll = fit(combined, outcomes, width + len(payment_columns))
    # Chi-square survival function with 3 degrees of freedom (four payment methods).
    statistic = max(0.0, 2 * (full_ll - reduced_ll))
    half = statistic / 2
    p_value = math.erfc(math.sqrt(half)) + 2 * math.sqrt(half / math.pi) * math.exp(-half)
    scores = [sum(coefficients[i] * value for i, value in row) for row in baseline]
    adjusted = {}
    print("\n2. Does payment method still matter after accounting for other recorded factors?")
    if p_value < 0.05:
        print("   Yes. Churn differed by payment method after adjustment.")
    else:
        print("   The data do not show a clear difference by payment method after adjustment.")
    print(f"   The model uses {len(customers):,} customers and adjusts for all recorded customer")
    print("   characteristics other than customer ID, including contract, tenure and charges.")
    print("   Payment method                     Observed churn   Adjusted churn")
    for method in methods:
        group = [row for row in customers if row[PAYMENT] == method]
        observed = proportion(group, OUTCOME, "Yes")
        offset = 0 if method == REFERENCE else coefficients[payment_columns[method]]
        adjusted[method] = sum(sigmoid(score + offset) for score in scores) / len(scores)
        print(f"   {method.replace('_', ' '):33} {observed:13.1%} {adjusted[method]:16.1%}")
    print("   Adjusted rates use the same mix of customer profiles for every method.")
    highest = max(adjusted, key=adjusted.get)
    lowest = min(adjusted, key=adjusted.get)
    gap = 100 * (adjusted[highest] - adjusted[lowest])
    print(f"   The highest and lowest adjusted rates are {gap:.1f} percentage points apart.")
    print(f"   Overall model comparison p-value: {p_value:.2g}.")
    print("   This is an association. The data cannot tell us whether switching payment methods")
    print("   would make a customer less likely to leave.")


def main():
    columns, customers = load_customers()
    describe_fiber(customers)
    compare_payment(columns, customers)


if __name__ == "__main__":
    main()
