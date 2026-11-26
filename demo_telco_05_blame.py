"""Describe fiber churn and estimate the adjusted payment-method association."""

import csv
import math
from collections import Counter
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
PAYMENT = "paymentMethod"
METHODS = {
    "Bank_transfer_(automatic)": "Automatic bank transfer",
    "Credit_card_(automatic)": "Automatic credit card",
    "Electronic_check": "Electronic check",
    "Mailed_check": "Mailed check",
}


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        fields = [name for name in reader.fieldnames if not name.endswith("X")]
        rows = []
        for raw in reader:
            row = {}
            for name in fields:
                value = raw[name].strip()
                if value in ("", "?"):
                    row[name] = None
                elif name[0].isupper():
                    row[name] = float(value)
                else:
                    row[name] = value
            if row["churn"] in ("Yes", "No"):
                rows.append(row)
    return rows, [name for name in fields if name not in ("customerID", "churn")]


def describe_fiber(rows):
    fiber = [row for row in rows if row["internetService"] == "Fiber_optic"]
    churned = [row for row in fiber if row["churn"] == "Yes"]
    stayed = [row for row in fiber if row["churn"] == "No"]
    print("1. What do fiber customers who leave have in common?")
    print(f"   {len(churned):,} of {len(fiber):,} fiber customers left "
          f"({len(churned) / len(fiber):.1%}).")
    print("   The table compares customers who left with fiber customers who stayed.")
    traits = [
        ("Month-to-month contract", "contract", lambda v: v == "Month_to_month"),
        ("First year of service (0–12 months)", "tenure", lambda v: int(v) <= 12),
        ("Electronic check", PAYMENT, lambda v: v == "Electronic_check"),
        ("No tech support add-on", "techSupport", lambda v: v == "No"),
        ("No online security add-on", "onlineSecurity", lambda v: v == "No"),
        ("Paperless billing", "paperlessBilling", lambda v: v == "Yes"),
    ]

    def share(group, field, matches):
        known = [row[field] for row in group if row[field] is not None]
        return sum(matches(value) for value in known) / len(known)

    comparison = [(label, share(churned, field, matches), share(stayed, field, matches))
                  for label, field, matches in traits]
    print(f"   {'Customer trait':38} {'Left':>7} {'Stayed':>7}")
    for label, left, retained in sorted(comparison, key=lambda item: item[1] - item[2],
                                        reverse=True):
        print(f"   {label:38} {left:7.1%} {retained:7.1%}")


def make_design(rows, fields):
    """Build sparse design rows with payment indicators in the last columns."""
    blocks = []
    size = 1  # Intercept
    for name in [field for field in fields if field != PAYMENT] + [PAYMENT]:
        counts = Counter(row[name] for row in rows)
        if name[0].isupper() and len(counts) > 2:
            values = sorted(row[name] for row in rows)
            low, middle, high = (values[len(values) * i // 4] for i in (1, 2, 3))
            scale = high - low
            blocks.append((name, size, (middle, scale)))
            size += 2
        else:
            levels = [level for level, _ in counts.most_common()]
            baseline = next(iter(METHODS)) if name == PAYMENT else levels[0]
            # Service-absence flags are already represented by the service fields.
            redundant = {"No_internet_service", "No_phone_service"}
            if baseline in redundant:
                baseline = "No"
            indicators = {level: size + i for i, level in enumerate(
                level for level in levels if level != baseline and level not in redundant
            )}
            blocks.append((name, size, indicators))
            size += len(indicators)

    design = []
    for row in rows:
        terms = [(0, 1.0)]
        for name, start, encoding in blocks:
            value = row[name]
            if isinstance(encoding, tuple):
                middle, scale = encoding
                centered = (value - middle) / scale
                terms.extend(((start, centered), (start + 1, max(0.0, centered))))
            elif value in encoding:
                terms.append((encoding[value], 1.0))
        design.append(terms)
    return design, size, blocks[-1][2]


def logistic(score):
    exponential = math.exp(-abs(score))
    return 1 / (1 + exponential) if score >= 0 else exponential / (1 + exponential)


def solve(matrix, rhs):
    """Solve a symmetric positive-definite system by Cholesky factorization."""
    size = len(rhs)
    for i in range(size):
        for j in range(i + 1):
            entry = matrix[i][j] - sum(matrix[i][k] * matrix[j][k] for k in range(j))
            matrix[i][j] = math.sqrt(entry) if i == j else entry / matrix[j][j]

    forward = []
    for i in range(size):
        forward.append((rhs[i] - sum(matrix[i][j] * forward[j] for j in range(i)))
                       / matrix[i][i])
    result = [0.0] * size
    for i in reversed(range(size)):
        result[i] = (forward[i] - sum(matrix[j][i] * result[j]
                                     for j in range(i + 1, size))) / matrix[i][i]
    return result


def log_likelihood(design, outcomes, beta):
    total = 0.0
    for terms, outcome in zip(design, outcomes):
        score = sum(beta[i] * value for i, value in terms)
        signed = score if outcome else -score
        total -= max(0.0, -signed) + math.log1p(math.exp(-abs(signed)))
    return total


def fit_logistic(design, outcomes, size):
    beta = [0.0] * size
    likelihood = log_likelihood(design, outcomes, beta)
    for _ in range(50):
        gradient = [0.0] * size
        information = [[0.0] * size for _ in range(size)]
        for terms, outcome in zip(design, outcomes):
            probability = logistic(sum(beta[i] * value for i, value in terms))
            weight = probability * (1 - probability)
            for position, (i, value) in enumerate(terms):
                gradient[i] += value * (outcome - probability)
                weighted = value * weight
                for j, other in terms[:position + 1]:
                    information[i][j] += weighted * other
        step = solve(information, gradient)
        fraction = 1.0
        while fraction >= 2 ** -20:
            candidate = [coefficient + fraction * delta
                         for coefficient, delta in zip(beta, step)]
            updated = log_likelihood(design, outcomes, candidate)
            if updated >= likelihood - 1e-10:
                if updated - likelihood < 1e-8:
                    return candidate, updated
                beta, likelihood = candidate, updated
                break
            fraction /= 2
        else:
            raise RuntimeError("Logistic regression could not improve the fit.")
    raise RuntimeError("Logistic regression did not converge.")


def assess_payment(rows, fields):
    complete = [row for row in rows if all(row[name] is not None for name in fields)]
    # Tenure is categorical. Groups with only one outcome fully separate and
    # contribute nothing to the likelihood-ratio comparison in the limit.
    tenure_outcomes = {}
    for row in complete:
        tenure_outcomes.setdefault(row["tenure"], set()).add(row["churn"])
    modeled = [row for row in complete if len(tenure_outcomes[row["tenure"]]) == 2]
    design, size, payment_columns = make_design(modeled, fields)
    outcomes = [row["churn"] == "Yes" for row in modeled]
    degrees = len(payment_columns)
    reduced = [[(i, value) for i, value in terms if i < size - degrees]
               for terms in design]
    _, without_payment = fit_logistic(reduced, outcomes, size - degrees)
    beta, with_payment = fit_logistic(design, outcomes, size)
    statistic = max(0.0, 2 * (with_payment - without_payment))
    # The chi-square survival function for three payment indicators.
    assert degrees == 3
    root = math.sqrt(statistic / 2)
    p_value = math.erfc(root) + 2 * root * math.exp(-root * root) / math.sqrt(math.pi)

    scores = [sum(beta[i] * value for i, value in terms) for terms in reduced]
    print("\n2. Does payment method still matter after accounting for other factors?")
    if p_value < 0.05:
        print("   Yes. Churn differed by payment method after adjustment.")
    else:
        print("   The data do not show a statistically clear difference after adjustment.")
    print(f"   Overall test across the four methods: p = {p_value:.3g}.")
    print(f"   {'Payment method':28} {'Observed':>9} {'Adjusted':>9}")
    adjusted = {}
    for method, label in METHODS.items():
        shift = beta[payment_columns[method]] if method in payment_columns else 0.0
        adjusted[method] = sum(logistic(score + shift) for score in scores) / len(scores)
        actual = [outcome for row, outcome in zip(modeled, outcomes) if row[PAYMENT] == method]
        print(f"   {label:28} {sum(actual) / len(actual):9.1%} {adjusted[method]:9.1%}")

    highest = max(adjusted, key=adjusted.get)
    lowest = min(adjusted, key=adjusted.get)
    gap = 100 * (adjusted[highest] - adjusted[lowest])
    print(f"   {METHODS[highest]} had the highest adjusted churn rate, "
          f"{gap:.1f} percentage points above {METHODS[lowest].lower()}.")
    print("   Adjusted rates apply each payment method to the same customer mix.")
    print(f"   The model used {len(modeled):,} of {len(rows):,} customers and accounted "
          "for contract, tenure, services, charges, and the other recorded customer traits.")
    if len(modeled) != len(rows):
        print(f"   It omitted {len(rows) - len(complete):,} customers with missing inputs "
              f"and {len(complete) - len(modeled):,} in tenure groups with only one outcome.")
    print("   These records cannot establish whether switching payment methods would reduce churn.")


def main():
    rows, fields = read_customers()
    describe_fiber(rows)
    assess_payment(rows, fields)


if __name__ == "__main__":
    main()
