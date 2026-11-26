"""Describe fiber churn and estimate payment-method associations."""
import csv
import math
from pathlib import Path
from statistics import mean, median, stdev


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PAYMENT = "paymentMethod"
METHODS = {
    "Electronic_check": "Electronic check",
    "Bank_transfer_(automatic)": "Automatic bank transfer",
    "Credit_card_(automatic)": "Automatic credit card",
    "Mailed_check": "Mailed check",
}
# A weak penalty stabilizes redundant service indicators and sparse tenure levels.
PENALTY = 0.1


def load_data():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = [
            name for name in reader.fieldnames
            if not name.endswith("X") and name not in {"customerID", "churn"}
        ]
        rows = []
        for raw in reader:
            row = {}
            for name in [*columns, "churn"]:
                value = raw[name].strip()
                if value in {"?", ""}:
                    row[name] = None
                else:
                    row[name] = float(value) if name[0].isupper() else value
            rows.append(row)
        return columns, rows


def describe_fiber(rows):
    fiber = [row for row in rows if row["internetService"] == "Fiber_optic"]
    left = [row for row in fiber if row["churn"] == "Yes"]
    stayed = [row for row in fiber if row["churn"] == "No"]
    print("1. What did fiber customers who left have in common?")
    print(f"   {len(left):,} of {len(left) + len(stayed):,} fiber customers with known outcomes "
          f"left ({len(left) / (len(left) + len(stayed)):.1%}).")
    print(f"   {'Characteristic':34} {'Left':>10} {'Stayed':>10}")
    for name, value, label in [
        ("contract", "Month_to_month", "Month-to-month contract"),
        ("techSupport", "No", "No tech support"),
        ("onlineSecurity", "No", "No online security"),
        (PAYMENT, "Electronic_check", "Electronic check"),
        ("dependents", "No", "No dependents"),
    ]:
        shares = [
            mean(row[name] == value for row in group if row[name] is not None)
            for group in (left, stayed)
        ]
        print(f"   {label:34} {shares[0]:10.1%} {shares[1]:10.1%}")
    # Tenure is a category in the model. Its labels are month counts here.
    months = [median(int(row["tenure"]) for row in group if row["tenure"] is not None)
              for group in (left, stayed)]
    print(f"   {'Median tenure in months':34} {months[0]:10g} {months[1]:10g}")
    print("   For a limited-budget outreach pilot, start with newer fiber customers")
    print("   on month-to-month contracts. These comparisons are descriptive.")


def design_matrix(columns, rows):
    """Build sparse feature vectors, with payment indicators at the end."""
    features = []
    for name in columns:
        if name == PAYMENT:
            continue
        values = [row[name] for row in rows]
        if name[0].isupper():
            center = mean(values)
            scale = stdev(values)
            if scale:
                features.append((name, center, scale))
        else:
            for level in sorted(set(values))[1:]:
                features.append((name, level, None))

    matrix = []
    for row in rows:
        vector = [(0, 1.0)]
        for index, (name, level, scale) in enumerate(features, 1):
            if scale is not None:
                vector.append((index, (row[name] - level) / scale))
            elif row[name] == level:
                vector.append((index, 1.0))
        matrix.append(vector)
    payment_indices = {
        method: len(features) + index
        for index, method in enumerate(list(METHODS)[1:], 1)
    }
    return matrix, payment_indices, len(features) + len(METHODS)


def sigmoid(value):
    decay = math.exp(-abs(value))
    return 1 / (1 + decay) if value >= 0 else decay / (1 + decay)


def score(vector, coefficients):
    return sum(coefficients[index] * value for index, value in vector)


def cholesky(matrix):
    """Factor a positive definite matrix stored as lower triangular rows."""
    factor = []
    for i, row in enumerate(matrix):
        current = []
        for j in range(i):
            cross = sum(a * b for a, b in zip(current, factor[j]))
            current.append((row[j] - cross) / factor[j][j])
        current.append(math.sqrt(row[i] - sum(value * value for value in current)))
        factor.append(current)
    return factor


def solve(factor, rhs):
    forward = []
    for row, value in zip(factor, rhs):
        forward.append((value - sum(a * b for a, b in zip(row, forward))) / row[-1])
    result = [0.0] * len(rhs)
    for i in reversed(range(len(rhs))):
        cross = sum(factor[j][i] * result[j] for j in range(i + 1, len(rhs)))
        result[i] = (forward[i] - cross) / factor[i][i]
    return result


def fit_logistic(matrix, outcomes, size):
    coefficients = [0.0] * size
    for _ in range(50):
        gradient = [0.0] + [-PENALTY * value for value in coefficients[1:]]
        information = [[0.0] * (i + 1) for i in range(size)]
        for i in range(1, size):
            information[i][i] = PENALTY
        for vector, outcome in zip(matrix, outcomes):
            probability = sigmoid(score(vector, coefficients))
            residual = outcome - probability
            weight = probability * (1 - probability)
            for position, (i, value) in enumerate(vector):
                gradient[i] += value * residual
                for j, other in vector[:position + 1]:
                    information[i][j] += weight * value * other
        factor = cholesky(information)
        step = solve(factor, gradient)
        if max(map(abs, step)) < 1e-7:
            return coefficients, factor
        coefficients = [value + change for value, change in zip(coefficients, step)]
    raise RuntimeError("Logistic regression did not converge")


def compare_payments(columns, rows):
    complete = [
        row for row in rows
        if all(row[name] is not None for name in [*columns, "churn"])
    ]
    base, indices, size = design_matrix(columns, complete)
    matrix = [
        vector + [(indices[row[PAYMENT]], 1.0)] if row[PAYMENT] in indices else vector
        for vector, row in zip(base, complete)
    ]
    outcomes = [row["churn"] == "Yes" for row in complete]
    coefficients, factor = fit_logistic(matrix, outcomes, size)
    base_scores = [score(vector, coefficients) for vector in base]

    print("\n2. Is payment method associated with churn after adjustment?")
    print(f"   The model compares payment methods across the same {len(complete):,} customer")
    print("   profiles, holding all recorded customer and account characteristics")
    print("   fixed. Each rate is the model's average for that payment method.")
    if len(complete) < len(rows):
        print(f"   The model excluded {len(rows) - len(complete):,} rows with missing data.")
    print(f"   {'Payment method':26} {'Observed':>10} {'Adjusted':>10} {'Odds vs. electronic check (95% interval)'}")
    lower_odds = []
    for method, label in METHODS.items():
        index = indices.get(method)
        effect = coefficients[index] if index is not None else 0.0
        observed = mean(outcome for row, outcome in zip(complete, outcomes)
                        if row[PAYMENT] == method)
        adjusted = mean(sigmoid(value + effect) for value in base_scores)
        comparison = "Reference"
        if index is not None:
            unit = [0.0] * size
            unit[index] = 1.0
            margin = 1.96 * math.sqrt(solve(factor, unit)[index])
            low, high = math.exp(effect - margin), math.exp(effect + margin)
            comparison = f"{math.exp(effect):.2f} ({low:.2f} to {high:.2f})"
            if high < 1:
                lower_odds.append(label.lower())
        print(f"   {label:26} {observed:10.1%} {adjusted:10.1%} {comparison}")
    if lower_odds:
        print("   Yes. Electronic check was associated with higher churn after adjustment.")
        print("   The approximate 95% intervals support higher odds versus "
              + ", ".join(lower_odds) + ".")
    else:
        print("   The model did not find a clear increase versus the other methods.")
    print("   These observational records cannot tell us whether switching payment")
    print("   methods would reduce churn.")


def main():
    columns, rows = load_data()
    describe_fiber(rows)
    compare_payments(columns, rows)


if __name__ == "__main__":
    main()
