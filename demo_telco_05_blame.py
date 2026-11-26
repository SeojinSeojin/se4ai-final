"""Profile fiber churn and estimate adjusted churn rates by payment method."""

import csv
import math
import statistics
from collections import Counter
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PAYMENT = "paymentMethod"
MISSING = "?"
PAYMENT_LABELS = {
    "Electronic_check": "Electronic check",
    "Mailed_check": "Mailed check",
    "Bank_transfer_(automatic)": "Automatic bank transfer",
    "Credit_card_(automatic)": "Automatic credit card",
}


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        columns = [
            name for name in reader.fieldnames
            if not name.endswith("X") and name not in {"customerID", "churn"}
        ]
        rows = []
        for record in reader:
            if record["churn"].strip() not in {"Yes", "No"}:
                continue
            row = {}
            for name in columns:
                value = record[name].strip() or MISSING
                row[name] = float(value) if name[0].isupper() and value != MISSING else value
            row["churn"] = record["churn"].strip() == "Yes"
            rows.append(row)
    return rows, columns


def describe_fiber(rows):
    fiber = [row for row in rows if row["internetService"] == "Fiber_optic"]
    churned = [row for row in fiber if row["churn"]]
    stayed = [row for row in fiber if not row["churn"]]
    print("1. What do fiber customers who leave have in common?")
    print(f"   {len(churned):,} of {len(fiber):,} fiber customers left "
          f"({len(churned) / len(fiber):.1%}).")
    print(f"   {'Characteristic':<34} {'Left':>8} {'Stayed':>8}")
    profiles = [
        ("Month-to-month contract", "contract", {"Month_to_month"}),
        ("No online security", "onlineSecurity", {"No"}),
        ("No tech support", "techSupport", {"No"}),
        ("First 12 months of service", "tenure", {str(n) for n in range(1, 13)}),
        ("Pays by electronic check", PAYMENT, {"Electronic_check"}),
        ("Paperless billing", "paperlessBilling", {"Yes"}),
    ]
    for label, column, values in profiles:
        shares = []
        for group in (churned, stayed):
            known = [row[column] for row in group if row[column] != MISSING]
            shares.append(sum(value in values for value in known) / len(known))
        print(f"   {label:<34} {shares[0]:>8.1%} {shares[1]:>8.1%}")
    print("   Start a small retention pilot with newer month-to-month fiber customers.")
    print("   The table compares one characteristic at a time.")


def encode(rows, columns):
    """Use sparse indicator columns and standardized numeric predictors."""
    encoders = {}
    size = 1  # Intercept
    for name in columns:
        counts = Counter(row[name] for row in rows)
        if name[0].isupper():
            observed = [row[name] for row in rows if row[name] != MISSING]
            center = statistics.mean(observed) if observed else 0
            scale = (statistics.pstdev(observed) if observed else 0) or 1
            mapping = {value: ((size, (value - center) / scale),)
                       for value in counts if value != MISSING}
            size += 1
            if MISSING in counts:
                mapping[MISSING] = ((size, 1.0),)
                size += 1
        else:
            reference = counts.most_common(1)[0][0]
            mapping = {reference: ()}
            for value in sorted(counts.keys() - {reference}):
                mapping[value] = ((size, 1.0),)
                size += 1
        encoders[name] = mapping

    # Keep payment columns separate so each account can be scored under each method.
    features = [
        [(0, 1.0)] + [
            term for name in columns if name != PAYMENT
            for term in encoders[name][row[name]]
        ]
        for row in rows
    ]
    return features, encoders[PAYMENT], size


def logistic(score):
    return 1.0 / (1.0 + math.exp(-score)) if score >= 0 else (
        math.exp(score) / (1.0 + math.exp(score))
    )


def solve_positive_definite(matrix, rhs):
    """Solve a symmetric positive definite system by Cholesky factorization."""
    size = len(rhs)
    lower = [[0.0] * size for _ in rhs]
    for i in range(size):
        for j in range(i + 1):
            value = matrix[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            lower[i][j] = math.sqrt(value) if i == j else value / lower[j][j]
    forward = []
    for i in range(size):
        forward.append((rhs[i] - sum(lower[i][j] * forward[j] for j in range(i)))
                       / lower[i][i])
    result = [0.0] * size
    for i in reversed(range(size)):
        result[i] = (forward[i] - sum(lower[j][i] * result[j] for j in range(i + 1, size))
                     ) / lower[i][i]
    return result


def fit_logistic(designs, outcomes, size):
    # A weak ridge penalty stabilizes overlapping service indicators and sparse tenure levels.
    penalty = 0.5
    weights = [0.0] * size
    designs = [sorted(design) for design in designs]
    for _ in range(40):
        gradient = [0.0] + [-penalty * weight for weight in weights[1:]]
        curvature = [[0.0] * size for _ in weights]
        for i in range(1, size):
            curvature[i][i] = penalty
        for design, outcome in zip(designs, outcomes):
            probability = logistic(sum(weights[i] * value for i, value in design))
            residual = outcome - probability
            variance = probability * (1.0 - probability)
            for position, (i, value) in enumerate(design):
                gradient[i] += value * residual
                weighted = value * variance
                for j, other in design[:position + 1]:
                    curvature[i][j] += weighted * other
        step = solve_positive_definite(curvature, gradient)
        weights = [weight + change for weight, change in zip(weights, step)]
        if max(map(abs, step)) < 1e-7:
            return weights
    raise RuntimeError("The churn model did not converge.")


def compare_payments(rows, columns):
    features, payment_terms, size = encode(rows, columns)
    designs = [terms + list(payment_terms[row[PAYMENT]]) for row, terms in zip(rows, features)]
    weights = fit_logistic(designs, [row["churn"] for row in rows], size)
    base_scores = [sum(weights[i] * value for i, value in terms) for terms in features]
    rates = {}
    print("\n2. Does payment method matter after accounting for other customer details?")
    print(f"   {'Payment method':<28} {'Observed':>9} {'Adjusted':>9}")
    for method, label in PAYMENT_LABELS.items():
        customers = [row for row in rows if row[PAYMENT] == method]
        observed = sum(row["churn"] for row in customers) / len(customers)
        offset = sum(weights[i] * value for i, value in payment_terms[method])
        adjusted = statistics.mean(logistic(score + offset) for score in base_scores)
        rates[method] = adjusted
        print(f"   {label:<28} {observed:>9.1%} {adjusted:>9.1%}")
    highest = max(rates, key=rates.get)
    lowest = min(rates, key=rates.get)
    gap = 100 * (rates[highest] - rates[lowest])
    print(f"   {PAYMENT_LABELS[highest]} had the highest adjusted churn, "
          f"{gap:.1f} percentage points above {PAYMENT_LABELS[lowest].lower()}.")
    print(f"   The adjusted rates come from a logistic model of all {len(rows):,} accounts.")
    print("   Each rate uses the same customers and holds all recorded details fixed")
    print("   except payment method. The model excludes customer ID.")
    print("   This comparison shows an association. A pilot could test whether offering")
    print("   a switch to automatic payment actually reduces churn.")


def main():
    rows, columns = load_customers()
    describe_fiber(rows)
    compare_payments(rows, columns)


if __name__ == "__main__":
    main()
