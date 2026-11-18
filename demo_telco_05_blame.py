"""Profile fiber churn and compare payment methods at the same customer mix."""

import csv
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median, pstdev


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
PAYMENT = "paymentMethod"
CHURN = "churn"
PAYMENT_NAMES = {
    "Electronic_check": "Electronic check",
    "Mailed_check": "Mailed check",
    "Bank_transfer_(automatic)": "Automatic bank transfer",
    "Credit_card_(automatic)": "Automatic credit card",
}


def read_data():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        fields = [name for name in reader.fieldnames if not name.endswith("X")]
        rows = []
        for raw in reader:
            row = {}
            for name in fields:
                value = raw[name].strip()
                if value in {"?", ""}:
                    row[name] = None
                elif name[0].isupper():
                    row[name] = float(value)
                else:
                    row[name] = value
            if row[CHURN] in {"Yes", "No"}:
                rows.append(row)
    return fields, rows


def fiber_profile(rows):
    fiber = [row for row in rows if row["internetService"] == "Fiber_optic"]
    left = [row for row in fiber if row[CHURN] == "Yes"]
    stayed = [row for row in fiber if row[CHURN] == "No"]
    print("1. What do fiber customers who leave have in common?")
    print(f"   {len(left):,} of {len(fiber):,} fiber customers left ({len(left)/len(fiber):.1%}).")
    print(f"   Median time as a customer: {median(int(row['tenure']) for row in left):g}"
          f" months for those who left vs {median(int(row['tenure']) for row in stayed):g}"
          " months for those who stayed.")
    print(f"   {'Customer trait':<31} {'Left':>8} {'Stayed':>8}")
    for label, field, value in [
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("No tech support", "techSupport", "No"),
        ("No online security", "onlineSecurity", "No"),
        ("Paperless billing", "paperlessBilling", "Yes"),
        ("Pays by electronic check", PAYMENT, "Electronic_check"),
    ]:
        left_share = mean(row[field] == value for row in left if row[field] is not None)
        stayed_share = mean(row[field] == value for row in stayed if row[field] is not None)
        print(f"   {label:<31} {left_share:>8.1%} {stayed_share:>8.1%}")
    print("   Short tenure and month-to-month contracts stand out. These are traits")
    print("   customers who left often shared, regardless of why they left.")


def design_matrix(fields, rows):
    """Keep all measured predictors except the unique customer ID."""
    design = [[(0, 1.0)] for row in rows]
    size = 1
    for field in fields:
        if field in {"customerID", CHURN, PAYMENT}:
            continue
        values = [row[field] for row in rows]
        if field == "tenure":  # MOOT stores this as a symbol, but it is months.
            values = [float(value) if value is not None else None for value in values]
        if (field[0].isupper() or field == "tenure") and len(set(values)) > 2:
            known = sorted(value for value in values if value is not None)
            center = median(known)
            knots = sorted({known[len(known) * part // 4] for part in (1, 2, 3)})
            for knot in [None, *knots]:
                basis = [
                    0.0 if value is None else
                    (value - center if knot is None else max(0.0, value - knot))
                    for value in values
                ]
                scale = pstdev(basis)
                if scale:
                    for features, value in zip(design, basis):
                        if value:
                            features.append((size, value / scale))
                    size += 1
            if None in values:
                for features, value in zip(design, values):
                    if value is None:
                        features.append((size, 1.0))
                size += 1
        else:
            levels = {value: size + i for i, value in enumerate(dict.fromkeys(values))}
            for features, value in zip(design, values):
                features.append((levels[value], 1.0))
            size += len(levels)
    return design, size


def sigmoid(score):
    if score >= 0:
        return 1 / (1 + math.exp(-score))
    odds = math.exp(score)
    return odds / (1 + odds)


def solve_positive_definite(matrix, rhs):
    """Solve using the lower triangle of the Hessian via Cholesky factorization."""
    size = len(rhs)
    lower = [[0.0] * size for _ in rhs]
    forward = [0.0] * size
    for i in range(size):
        for j in range(i + 1):
            value = matrix[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            lower[i][j] = math.sqrt(value) if i == j else value / lower[j][j]
        forward[i] = (rhs[i] - sum(lower[i][j] * forward[j] for j in range(i))) / lower[i][i]
    answer = [0.0] * size
    for i in reversed(range(size)):
        answer[i] = (forward[i] - sum(lower[j][i] * answer[j] for j in range(i + 1, size))) / lower[i][i]
    return answer


def fit_logistic(design, outcomes, size):
    ridge = 1.0
    weights = [0.0] * size

    def loss(candidate):
        total = ridge * sum(value * value for value in candidate[1:]) / 2
        for features, outcome in zip(design, outcomes):
            score = sum(candidate[i] * value for i, value in features)
            total += max(score, 0) - outcome * score + math.log1p(math.exp(-abs(score)))
        return total

    current_loss = loss(weights)
    for _ in range(60):
        gradient = [0.0] + [ridge * weight for weight in weights[1:]]
        hessian = [[0.0] * size for _ in weights]
        for i in range(1, size):
            hessian[i][i] = ridge
        for features, outcome in zip(design, outcomes):
            probability = sigmoid(sum(weights[i] * value for i, value in features))
            residual = probability - outcome
            variance = probability * (1 - probability)
            for pos, (i, value) in enumerate(features):
                gradient[i] += residual * value
                for j, other in features[:pos + 1]:
                    hessian[i][j] += variance * value * other
        if max(map(abs, gradient)) < 1e-5:
            return weights
        direction = solve_positive_definite(hessian, gradient)
        step = 1.0
        while step >= 2 ** -20:
            candidate = [weight - step * delta for weight, delta in zip(weights, direction)]
            candidate_loss = loss(candidate)
            if candidate_loss < current_loss:
                weights, current_loss = candidate, candidate_loss
                break
            step /= 2
        else:
            break
    raise RuntimeError("The churn model did not converge.")


def payment_comparison(fields, rows):
    rows = [row for row in rows if row[PAYMENT] is not None]
    methods = sorted({row[PAYMENT] for row in rows})
    design, size = design_matrix(fields, rows)
    indexes = {method: size + i for i, method in enumerate(methods)}
    observed = Counter(row[PAYMENT] for row in rows)
    churned = Counter(row[PAYMENT] for row in rows if row[CHURN] == "Yes")
    outcomes = [row[CHURN] == "Yes" for row in rows]
    training = [features + [(indexes[row[PAYMENT]], 1.0)] for features, row in zip(design, rows)]
    weights = fit_logistic(training, outcomes, size + len(methods))
    base_scores = [sum(weights[i] * value for i, value in features) for features in design]
    adjusted = {
        method: mean(sigmoid(score + weights[indexes[method]]) for score in base_scores)
        for method in methods
    }

    print("\n2. Does payment method still matter after accounting for other customer traits?")
    print(f"   {'Payment method':<26} {'Customers':>10} {'Observed':>10} {'Adjusted':>10}")
    for method in sorted(methods, key=adjusted.get, reverse=True):
        print(f"   {PAYMENT_NAMES[method]:<26} {observed[method]:>10,}"
              f" {churned[method]/observed[method]:>10.1%} {adjusted[method]:>10.1%}")
    highest = max(adjusted, key=adjusted.get)
    lowest = min(adjusted, key=adjusted.get)
    gap = 100 * (adjusted[highest] - adjusted[lowest])
    print(f"   {PAYMENT_NAMES[highest]} has the highest adjusted churn rate,")
    print(f"   {gap:.1f} percentage points above {PAYMENT_NAMES[lowest].lower()}, the lowest.")
    print("   Adjusted rates are model estimates for the same customer mix under each")
    print("   payment method. The model accounts for demographics, tenure, services,")
    print("   contract, billing and charges using all customers with a known payment method.")
    print("   Payment method remains associated with churn. These records alone cannot")
    print("   tell us whether switching how a customer pays would make them stay.")


def main():
    fields, rows = read_data()
    fiber_profile(rows)
    payment_comparison(fields, rows)


if __name__ == "__main__":
    main()
