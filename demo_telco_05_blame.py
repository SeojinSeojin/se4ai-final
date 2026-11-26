"""Describe fiber churn and estimate adjusted payment-method associations."""

import csv
import math
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PAYMENT = "paymentMethod"
BANK = "Bank_transfer_(automatic)"
OUTCOME = "churn"
TENURE = "tenure"


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = [column for column in reader.fieldnames
                   if not column.endswith("X") and column != "customerID"]
        rows = []
        for record in reader:
            row = {}
            for column in columns:
                value = record[column].strip()
                if value in {"", "?"}:
                    row[column] = None
                elif column[0].isupper() or column == TENURE:
                    # Tenure is stored as month counts despite its lowercase header.
                    row[column] = float(value)
                else:
                    row[column] = value
            rows.append(row)
    return rows


def describe_fiber(rows):
    fiber = [row for row in rows if row["internetService"] == "Fiber_optic"]
    left = [row for row in fiber if row[OUTCOME] == "Yes"]
    stayed = [row for row in fiber if row[OUTCOME] == "No"]
    known = len(left) + len(stayed)

    print("1. What do fiber customers who leave have in common?")
    print(f"   {len(left):,} of {known:,} fiber customers with a known outcome "
          f"left ({len(left) / known:.1%}).")
    profiles = [
        ("contract", "Month_to_month", "Month-to-month contract"),
        ("onlineSecurity", "No", "No online security"),
        ("techSupport", "No", "No tech support"),
        (PAYMENT, "Electronic_check", "Paid by electronic check"),
        ("dependents", "No", "No dependents"),
        ("paperlessBilling", "Yes", "Paperless billing"),
    ]
    print(f"   {'Customer characteristic':<28} {'Left':>9} {'Stayed':>9}")
    for column, value, label in profiles:
        shares = []
        for group in (left, stayed):
            known_values = [row[column] for row in group if row[column] is not None]
            shares.append(sum(item == value for item in known_values) / len(known_values))
        print(f"   {label:<28} {shares[0]:>9.1%} {shares[1]:>9.1%}")
    for column, label, prefix in [
        (TENURE, "Median months as a customer", ""),
        ("MonthlyCharges-", "Median monthly bill", "$"),
    ]:
        values = [median(row[column] for row in group if row[column] is not None)
                  for group in (left, stayed)]
        cells = [f"{prefix}{value:.2f}" if prefix else f"{value:g}" for value in values]
        print(f"   {label:<28} {cells[0]:>9} {cells[1]:>9}")
    print("   These patterns can help prioritize outreach on a limited budget.")


def encode(rows):
    controls = []
    for column in rows[0]:
        if column in {OUTCOME, PAYMENT}:
            continue
        if column == TENURE:
            # Allow the relationship with churn to change at 6, 12 and 24 months.
            for knot in (0, 6, 12, 24):
                controls.append([max(0, row[column] - knot) / 12 for row in rows])
        elif column[0].isupper():
            values = [row[column] for row in rows]
            span = max(values) - min(values)
            if span:
                center = sum(values) / len(values)
                controls.append([(value - center) / span for value in values])
        else:
            # Phone and internet availability already encode these distinctions.
            values = ["No" if row[column] in {"No_phone_service", "No_internet_service"}
                      else row[column] for row in rows]
            for level in sorted(set(values))[1:]:
                controls.append([float(value == level) for value in values])
    return [(1.0, *values) for values in zip(*controls)]


def sigmoid(score):
    if score >= 0:
        return 1 / (1 + math.exp(-score))
    exponential = math.exp(score)
    return exponential / (1 + exponential)


def solve(matrix, vector):
    """Solve a positive definite system by Cholesky factorization."""
    size = len(vector)
    lower = [[0.0] * size for _ in vector]
    for i in range(size):
        for j in range(i + 1):
            remainder = matrix[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            lower[i][j] = math.sqrt(remainder) if i == j else remainder / lower[j][j]
    forward = []
    for i, value in enumerate(vector):
        forward.append((value - sum(lower[i][j] * forward[j] for j in range(i)))
                       / lower[i][i])
    result = [0.0] * size
    for i in reversed(range(size)):
        result[i] = (forward[i] - sum(lower[j][i] * result[j] for j in range(i + 1, size))
                     ) / lower[i][i]
    return result


def log_likelihood(features, outcomes, coefficients):
    total = 0.0
    for row, outcome in zip(features, outcomes):
        score = sum(coefficients[i] * value for i, value in row)
        loss_score = -score if outcome else score
        total -= max(loss_score, 0) + math.log1p(math.exp(-abs(loss_score)))
    return total


def fit_logistic(design, outcomes):
    size = len(design[0])
    features = [[(i, value) for i, value in enumerate(row) if value] for row in design]
    coefficients = [0.0] * size
    likelihood = log_likelihood(features, outcomes, coefficients)
    for _ in range(50):
        gradient = [0.0] * size
        information = [[0.0] * size for _ in range(size)]
        for row, outcome in zip(features, outcomes):
            probability = sigmoid(sum(coefficients[i] * value for i, value in row))
            residual = outcome - probability
            weight = probability * (1 - probability)
            for i, value in row:
                gradient[i] += value * residual
                weighted = weight * value
                for j, other in row:
                    if j > i:
                        break
                    information[i][j] += weighted * other
        step = solve(information, gradient)
        scale = 1.0
        while scale >= 2**-20:
            candidate = [coef + scale * delta for coef, delta in zip(coefficients, step)]
            updated = log_likelihood(features, outcomes, candidate)
            if updated >= likelihood - 1e-10:
                break
            scale /= 2
        else:
            raise RuntimeError("Could not find an improving logistic regression step")
        if abs(updated - likelihood) < 1e-8:
            return candidate, updated
        coefficients, likelihood = candidate, updated
    raise RuntimeError("Logistic regression did not converge")


def compare_payments(rows):
    complete = [row for row in rows if row[OUTCOME] in {"Yes", "No"}
                and None not in row.values()]
    outcomes = [row[OUTCOME] == "Yes" for row in complete]
    controls = encode(complete)
    methods = [BANK, *sorted({row[PAYMENT] for row in complete} - {BANK})]
    design = [control + tuple(float(row[PAYMENT] == method) for method in methods[1:])
              for row, control in zip(complete, controls)]
    coefficients, full = fit_logistic(design, outcomes)
    _, reduced = fit_logistic(controls, outcomes)

    # Chi-square survival probability for three payment indicators.
    if len(methods) != 4:
        raise ValueError("Expected four payment methods for the joint test")
    root = math.sqrt(max(0.0, full - reduced))
    p_value = math.erfc(root) + 2 * root * math.exp(-root**2) / math.sqrt(math.pi)
    print("\n2. Does payment method matter after accounting for other customer details?")
    if p_value < 0.05:
        print("   Yes. Payment method was associated with churn after adjustment.")
    else:
        print("   The data did not show a clear association after adjustment.")
    p_label = "p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}"
    print(f"   Compared two logistic models on {len(complete):,} complete records "
          f"(overall payment-method test, {p_label}).")
    print("   The models account for tenure, bills, contracts, demographics, and all")
    print("   other recorded customer and service characteristics, excluding customer ID.")
    if len(complete) < len(rows):
        print(f"   Excluded {len(rows) - len(complete):,} records with missing data.")
    print("   Estimated churn if the same customer mix were scored under each method")
    scores = [sum(coef * value for coef, value in zip(coefficients, row))
              for row in controls]
    offsets = [0.0, *coefficients[len(controls[0]):]]
    rates = [sum(sigmoid(score + offset) for score in scores) / len(scores)
             for offset in offsets]
    for method, rate in zip(methods, rates):
        label = method.replace("_", " ").capitalize()
        difference = "" if method == BANK else f" ({(rate - rates[0]) * 100:+.1f} points)"
        print(f"   {label:<28} {rate:>6.1%}{difference}")
    print("   Differences are in percentage points versus automatic bank transfer.")
    print("   The records cannot establish whether changing how someone pays would")
    print("   change their chance of leaving.")


def main():
    rows = read_customers()
    describe_fiber(rows)
    compare_payments(rows)


if __name__ == "__main__":
    main()
