"""Describe fiber churn and estimate adjusted churn rates by payment method."""

import csv
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median, stdev


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
PAYMENT = "paymentMethod"
OUTCOME = "churn"


def readable(value):
    return value.replace("_", " ").replace("  ", " ")


def is_numeric(name):
    return name[0].isupper() or name.endswith(("+", "-"))


def fiber_profile(rows):
    fiber = [row for row in rows if row["internetService"] == "Fiber_optic"]
    left = [row for row in fiber if row[OUTCOME] == "Yes"]
    stayed = [row for row in fiber if row[OUTCOME] == "No"]
    print("1. What do fiber customers who leave have in common?")
    print(f"   {len(left):,} of {len(fiber):,} fiber customers left ({len(left)/len(fiber):.1%}).")
    print("   Among traits shared by most who left, these were especially")
    print("   more common than among fiber customers who stayed:")
    traits = []
    labels = {
        "contract": "Contract",
        "onlineSecurity": "Online security",
        "techSupport": "Tech support",
        "partner": "Partner",
        "dependents": "Dependents",
        PAYMENT: "Payment method",
        "onlineBackup": "Online backup",
        "deviceProtection": "Device protection",
        "paperlessBilling": "Paperless billing",
    }
    for name, label in labels.items():
        counts_left = Counter(row[name] for row in left if row[name] != "?")
        counts_stayed = Counter(row[name] for row in stayed if row[name] != "?")
        for value, count in counts_left.items():
            left_share = count / counts_left.total()
            stayed_share = counts_stayed[value] / counts_stayed.total()
            if left_share >= 0.5 and left_share > stayed_share:
                traits.append((left_share - stayed_share, label, value, left_share, stayed_share))
    for _, label, value, left_share, stayed_share in sorted(traits, reverse=True)[:5]:
        print(f"   - {label}, {readable(value)}: {left_share:.0%} of leavers vs. {stayed_share:.0%} of stayers.")
    for name, label, unit in [
        ("tenure", "Time as a customer", " months"),
        ("MonthlyCharges-", "Monthly bill", ""),
    ]:
        medians = [median(float(row[name]) for row in group if row[name] != "?")
                   for group in (left, stayed)]
        if unit:
            first, second = (f"{value:g}{unit}" for value in medians)
        else:
            first, second = (f"${value:.2f}" for value in medians)
        print(f"   - {label}: median {first} for leavers vs. {second} for stayers.")


def encode(rows):
    """Use sparse indicator features for symbolic columns, including tenure."""
    features = [[] for _ in rows]
    payments = [row[PAYMENT] for row in rows]
    levels = sorted(set(payments), key=lambda value: (value != "Bank_transfer_(automatic)", value))
    # Column zero is the intercept. Payment columns follow it.
    size = len(levels)
    for name in rows[0]:
        if name in {"customerID", OUTCOME, PAYMENT} or name.endswith("X"):
            continue
        values = [row[name] for row in rows]
        if is_numeric(name):
            observed = [float(value) for value in values if value != "?"]
            center = mean(observed)
            scale = stdev(observed) or 1.0
            for value, row_features in zip(values, features):
                if value != "?":
                    row_features.append((size, (float(value) - center) / scale))
            size += 1
            if "?" in values:
                for value, row_features in zip(values, features):
                    if value == "?":
                        row_features.append((size, 1.0))
                size += 1
        else:
            counts = Counter(values)
            columns = {}
            for value in sorted(counts.keys() - {counts.most_common(1)[0][0]}):
                columns[value] = size
                size += 1
            for value, row_features in zip(values, features):
                if value in columns:
                    row_features.append((columns[value], 1.0))
    return features, levels, size


def probability(score):
    exp_score = math.exp(-abs(score))
    return 1 / (1 + exp_score) if score >= 0 else exp_score / (1 + exp_score)


def solve(matrix, vector):
    """Solve a positive definite system by Cholesky decomposition."""
    size = len(vector)
    lower = [[0.0] * size for _ in vector]
    for i in range(size):
        for j in range(i + 1):
            value = matrix[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            lower[i][j] = math.sqrt(value) if i == j else value / lower[j][j]
    forward = []
    for i in range(size):
        forward.append((vector[i] - sum(lower[i][j] * forward[j] for j in range(i))) / lower[i][i])
    result = [0.0] * size
    for i in reversed(range(size)):
        result[i] = (forward[i] - sum(lower[j][i] * result[j] for j in range(i + 1, size))) / lower[i][i]
    return result


def fit(design, outcomes, size):
    # A small ridge penalty stabilizes overlapping service indicators.
    coefficients = [0.0] * size
    for _ in range(50):
        gradient = [0.0] + [-value for value in coefficients[1:]]
        information = [[0.0] * size for _ in coefficients]
        for i in range(1, size):
            information[i][i] = 1.0
        for features, outcome in zip(design, outcomes):
            p = probability(sum(coefficients[i] * value for i, value in features))
            weight = p * (1 - p)
            for position, (i, value) in enumerate(features):
                gradient[i] += value * (outcome - p)
                for j, other in features[:position + 1]:
                    information[i][j] += weight * value * other
        step = solve(information, gradient)
        if max(map(abs, step)) < 1e-7:
            return coefficients, information
        coefficients = [value + change for value, change in zip(coefficients, step)]
    raise RuntimeError("The churn model did not converge.")


def adjusted_payments(rows):
    rows = [row for row in rows if row[PAYMENT] != "?"]
    features, levels, size = encode(rows)
    payment_columns = {value: i for i, value in enumerate(levels)}
    design = []
    for row, row_features in zip(rows, features):
        column = payment_columns[row[PAYMENT]]
        payment_feature = [(column, 1.0)] if column else []
        design.append([(0, 1.0)] + payment_feature + row_features)
    coefficients, information = fit(design, [row[OUTCOME] == "Yes" for row in rows], size)

    rates = []
    derivatives = []
    for column in range(len(levels)):
        total = 0.0
        derivative = [0.0] * size
        for row_features in features:
            score = coefficients[0] + (coefficients[column] if column else 0.0)
            score += sum(coefficients[i] * value for i, value in row_features)
            p = probability(score)
            weight = p * (1 - p)
            total += p
            derivative[0] += weight
            if column:
                derivative[column] += weight
            for i, value in row_features:
                derivative[i] += weight * value
        rates.append(total / len(rows))
        derivatives.append([value / len(rows) for value in derivative])

    print("\n2. Does payment method still matter after accounting for other recorded factors?")
    print("   Estimated churn using the same customer mix for every payment method:")
    print(f"   - {readable(levels[0])}: {rates[0]:.1%} (comparison group)")
    higher = []
    lower = []
    for level, rate, derivative in zip(levels[1:], rates[1:], derivatives[1:]):
        difference = rate - rates[0]
        contrast = [value - base for value, base in zip(derivative, derivatives[0])]
        variance = sum(a * b for a, b in zip(contrast, solve(information, contrast)))
        margin = 1.96 * math.sqrt(variance)
        print(f"   - {readable(level)}: {rate:.1%} ({100*difference:+.1f} percentage points, "
              f"approx. 95% interval {100*(difference-margin):+.1f} to {100*(difference+margin):+.1f})")
        if difference > margin:
            higher.append(readable(level).lower())
        if difference < -margin:
            lower.append(readable(level).lower())
    if higher or lower:
        print(f"   Yes, as an association. Compared with {readable(levels[0]).lower()}:")
        if higher:
            print(f"   Estimated churn was higher with {', '.join(higher)}.")
        if lower:
            print(f"   Estimated churn was lower with {', '.join(lower)}.")
    else:
        print("   The adjusted comparisons show no clear difference from the comparison group.")
    print("   The model accounts for recorded customer traits, services, contracts,")
    print("   tenure, billing and charges. These records cannot establish whether")
    print("   changing a customer's payment method would reduce churn.")


def main():
    with DATA.open(newline="", encoding="utf-8") as source:
        rows = [{name: value.strip() or "?" for name, value in row.items()}
                for row in csv.DictReader(source)]
    rows = [row for row in rows if row[OUTCOME] in {"Yes", "No"}]
    fiber_profile(rows)
    adjusted_payments(rows)


if __name__ == "__main__":
    main()
