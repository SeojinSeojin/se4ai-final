"""Describe fiber churn and estimate adjusted payment associations."""
import csv
import math
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
PAYMENT = "paymentMethod"
BANK = "Bank_transfer_(automatic)"
ELECTRONIC = "Electronic_check"
PAYMENT_LABELS = {
    BANK: "Automatic bank transfer",
    "Credit_card_(automatic)": "Automatic credit card",
    ELECTRONIC: "Electronic check",
    "Mailed_check": "Mailed check",
}


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        # The file's customerID has no X suffix, but it is a unique identifier.
        predictors = [
            name for name in reader.fieldnames
            if name not in {"customerID", "churn", PAYMENT} and not name.endswith("X")
        ]
        customers = [
            {name: value.strip() or "?" for name, value in row.items()}
            for row in reader
        ]
    return [row for row in customers if row["churn"] in {"Yes", "No"}], predictors


def fiber_profile(customers):
    fiber = [row for row in customers if row["internetService"] == "Fiber_optic"]
    left = [row for row in fiber if row["churn"] == "Yes"]
    stayed = [row for row in fiber if row["churn"] == "No"]
    traits = [
        ("Month-to-month contract", lambda r: r["contract"] == "Month_to_month"),
        ("Paperless billing", lambda r: r["paperlessBilling"] == "Yes"),
        ("Pays by electronic check", lambda r: r[PAYMENT] == ELECTRONIC),
        ("No online security", lambda r: r["onlineSecurity"] == "No"),
        ("No tech support", lambda r: r["techSupport"] == "No"),
        ("No online backup", lambda r: r["onlineBackup"] == "No"),
        ("No device protection", lambda r: r["deviceProtection"] == "No"),
        ("First year of service", lambda r: r["tenure"] != "?" and int(r["tenure"]) <= 12),
        ("No partner", lambda r: r["partner"] == "No"),
        ("No dependents", lambda r: r["dependents"] == "No"),
    ]
    comparisons = []
    for label, matches in traits:
        among_left = sum(map(matches, left)) / len(left)
        among_stayed = sum(map(matches, stayed)) / len(stayed)
        if among_left >= 0.5 and among_left > among_stayed:
            comparisons.append((among_left - among_stayed, label, among_left, among_stayed))

    print("What do fiber customers who leave have in common?")
    print(f"{len(left):,} of {len(fiber):,} fiber customers left ({len(left) / len(fiber):.1%}).")
    print("The biggest gaps among these common traits were:")
    for _, label, among_left, among_stayed in sorted(comparisons, reverse=True)[:6]:
        print(f"  {label}: {among_left:.0%} of those who left vs. {among_stayed:.0%} of those who stayed.")
    print("These traits can overlap within the same customer.")


def encode_controls(customers, predictors):
    """Use reference levels for categories and piecewise linear numeric terms."""
    encoded = [[] for _ in customers]
    column = 1  # Intercept.
    for name in predictors:
        values = [row[name] for row in customers]
        # Tenure is spelled lowercase but records ordered months.
        if name[0].isupper() or name == "tenure":
            observed = sorted(float(value) for value in values if value != "?")
            if not observed:
                continue
            low, high = observed[0], observed[-1]
            if low == high:
                points = []
            else:
                quartiles = {observed[len(observed) * q // 4] for q in (1, 2, 3)}
                points = [low] + sorted(quartiles - {low, high})
            midpoint = observed[len(observed) // 2]
            for knot in points:
                for features, value in zip(encoded, values):
                    number = midpoint if value == "?" else float(value)
                    weight = max(0, number - knot) / (high - low)
                    if weight:
                        features.append((column, weight))
                column += 1
            if "?" in values:
                for features, value in zip(encoded, values):
                    if value == "?":
                        features.append((column, 1.0))
                column += 1
        else:
            levels = sorted(set(values))
            for level in levels[1:]:
                for features, value in zip(encoded, values):
                    if value == level:
                        features.append((column, 1.0))
                column += 1
    return [ [(0, 1.0)] + features for features in encoded], column


def sigmoid(score):
    if score >= 0:
        return 1 / (1 + math.exp(-score))
    odds = math.exp(score)
    return odds / (1 + odds)


def solve(matrix, rhs):
    """Solve a symmetric positive definite system using Cholesky factorization."""
    size = len(rhs)
    lower = [[0.0] * size for _ in rhs]
    for i in range(size):
        for j in range(i + 1):
            residual = matrix[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            lower[i][j] = math.sqrt(residual) if i == j else residual / lower[j][j]
    forward = []
    for i in range(size):
        forward.append((rhs[i] - sum(lower[i][j] * forward[j] for j in range(i))) / lower[i][i])
    result = [0.0] * size
    for i in reversed(range(size)):
        result[i] = (
            forward[i] - sum(lower[j][i] * result[j] for j in range(i + 1, size))
        ) / lower[i][i]
    return result


def fit_logistic(rows, size):
    # A small ridge penalty handles overlapping service indicators and charges.
    penalty = 0.1
    coefficients = [0.0] * size
    for _ in range(30):
        gradient = [0.0] + [-penalty * value for value in coefficients[1:]]
        information = [[0.0] * size for _ in coefficients]
        for i in range(1, size):
            information[i][i] = penalty
        for features, outcome in rows:
            probability = sigmoid(sum(coefficients[i] * value for i, value in features))
            variance = probability * (1 - probability)
            for position, (i, value) in enumerate(features):
                gradient[i] += value * (outcome - probability)
                weighted = value * variance
                for j, other in features[:position + 1]:
                    information[i][j] += weighted * other
        step = solve(information, gradient)
        if max(map(abs, step)) < 1e-7:
            return coefficients, information
        coefficients = [value + change for value, change in zip(coefficients, step)]
    raise RuntimeError("The adjusted churn model did not converge.")


def payment_analysis(customers, predictors):
    known = [row for row in customers if row[PAYMENT] != "?"]
    controls, size = encode_controls(known, predictors)
    methods = [BANK] + sorted({row[PAYMENT] for row in known} - {BANK})
    payment_columns = {method: size + i for i, method in enumerate(methods[1:])}
    model_rows = []
    for row, features in zip(known, controls):
        payment_column = payment_columns.get(row[PAYMENT])
        if payment_column is not None:
            features = features + [(payment_column, 1.0)]
        model_rows.append((features, row["churn"] == "Yes"))

    coefficients, information = fit_logistic(model_rows, size + len(methods) - 1)
    scores = [sum(coefficients[i] * value for i, value in features) for features in controls]
    effects = {BANK: 0.0}
    effects.update({method: coefficients[i] for method, i in payment_columns.items()})

    print("\nDoes payment method still matter after accounting for other customer details?")
    print(f"Adjusted churn estimates for {len(known):,} customers, using the same customer mix")
    print("for each payment method and accounting for all recorded customer details except ID.")
    for method in methods:
        average = sum(sigmoid(score + effects[method]) for score in scores) / len(scores)
        print(f"  {PAYMENT_LABELS.get(method, method)}: {average:.1%}")

    print("Electronic check compared with each other method (adjusted churn odds):")
    all_higher = True
    for method in methods:
        if method == ELECTRONIC:
            continue
        contrast = [0.0] * len(coefficients)
        contrast[payment_columns[ELECTRONIC]] = 1.0
        if method != BANK:
            contrast[payment_columns[method]] = -1.0
        direction = solve(information, contrast)
        margin = 1.96 * math.sqrt(sum(a * b for a, b in zip(contrast, direction)))
        difference = effects[ELECTRONIC] - effects[method]
        all_higher &= difference > margin
        print(f"  vs. {PAYMENT_LABELS.get(method, method)}: {math.exp(difference):.2f} times "
              f"(approx. 95% interval {math.exp(difference - margin):.2f}–"
              f"{math.exp(difference + margin):.2f})")

    if all_higher:
        print("Yes. Electronic-check customers had higher estimated churn after adjustment")
        print("than customers using any of the other methods.")
    else:
        print("The adjusted estimates and intervals above show which differences the data support.")
    print("The data show an association. Whether switching payment methods would reduce")
    print("churn remains unknown.")


def main():
    customers, predictors = load_customers()
    fiber_profile(customers)
    payment_analysis(customers, predictors)


if __name__ == "__main__":
    main()
