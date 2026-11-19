"""Describe fiber churn and estimate payment associations in the Telco data."""

import csv
import math
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PAYMENT = "paymentMethod"
OUTCOME = "churn"


def read_data():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        # This dataset's account identifier is unique but has no predictive meaning.
        columns = [name for name in reader.fieldnames
                   if not name.endswith("X") and name != "customerID"]
        rows = []
        for raw in reader:
            row = {}
            for name in columns:
                value = raw[name].strip()
                if value in {"?", ""}:
                    row[name] = None
                else:
                    row[name] = float(value) if name[0].isupper() else value
            if row[OUTCOME] in {"Yes", "No"}:
                rows.append(row)
    return rows, [name for name in columns if name != OUTCOME]


def describe_fiber(rows):
    fiber = [row for row in rows if row["internetService"] == "Fiber_optic"]
    left = [row for row in fiber if row[OUTCOME] == "Yes"]
    stayed = [row for row in fiber if row[OUTCOME] == "No"]

    print("1. What do fiber customers who leave tend to have in common?")
    print(f"   {len(left):,} of {len(fiber):,} fiber customers left ({len(left)/len(fiber):.1%}).")
    print("   Share with each trait among fiber customers who left vs. those who stayed:")
    traits = [
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("No online security", "onlineSecurity", "No"),
        ("No tech support", "techSupport", "No"),
        ("Electronic check", PAYMENT, "Electronic_check"),
        ("Paperless billing", "paperlessBilling", "Yes"),
    ]
    for label, name, value in traits:
        shares = []
        for group in (left, stayed):
            known = [row[name] for row in group if row[name] is not None]
            shares.append(known.count(value) / len(known))
        print(f"   {label:24} {shares[0]:5.1%} vs. {shares[1]:5.1%}")

    # Tenure is symbolic in the model, but its month labels can be ordered here.
    months = [median(int(row["tenure"]) for row in group if row["tenure"] is not None)
              for group in (left, stayed)]
    print(f"   Median time as a customer was {months[0]:g} months vs. {months[1]:g} months.")
    print("   These are comparisons within fiber and describe each trait separately.")


def design(rows, controls):
    """Build sparse rows with indicator columns and piecewise-linear charge terms."""
    encoded = [[(0, 1.0)] for row in rows]
    width = 1
    for name in controls:
        values = [row[name] for row in rows]
        if name == "tenure":
            # Pool the tiny zero-month group with the first month to avoid separation.
            values = ["1" if value == "0" else value for value in values]
        levels = sorted(set(values))
        if name[0].isupper() and len(levels) > 2:
            ordered = sorted(values)
            scale = levels[-1] - levels[0]
            middle = median(ordered)
            scaled = [(value - middle) / scale for value in values]
            quartiles = {ordered[len(ordered) * i // 4] for i in (1, 2, 3)}
            knots = [(value - middle) / scale for value in sorted(quartiles)
                     if levels[0] < value < levels[-1]]
            for features, value in zip(encoded, scaled):
                features.append((width, value))
                features.extend((width + i, value - knot)
                                for i, knot in enumerate(knots, 1) if value > knot)
            width += 1 + len(knots)
        else:
            indices = {value: width + i for i, value in enumerate(levels[1:])}
            for features, value in zip(encoded, values):
                if value in indices:
                    features.append((indices[value], 1.0))
            width += len(indices)
    return encoded, width


def solve_information(matrix, score):
    """Solve the Newton step by Cholesky, skipping redundant indicator columns."""
    size = len(score)
    active = []
    for i in range(size):
        row = matrix[i]
        for j in active:
            row[j] = (row[j] - sum(row[k] * matrix[j][k] for k in active if k < j)
                      ) / matrix[j][j]
        diagonal = row[i] - sum(row[j] ** 2 for j in active)
        if diagonal > 1e-9:
            row[i] = math.sqrt(diagonal)
            active.append(i)

    forward = [0.0] * size
    step = [0.0] * size
    for i in active:
        forward[i] = (score[i] - sum(matrix[i][j] * forward[j] for j in active if j < i)
                      ) / matrix[i][i]
    for i in reversed(active):
        step[i] = (forward[i] - sum(matrix[j][i] * step[j] for j in active if j > i)
                   ) / matrix[i][i]
    return step, len(active)


def logistic(value):
    tail = math.exp(-abs(value))
    return 1 / (1 + tail) if value >= 0 else tail / (1 + tail)


def fit(encoded, outcomes, width):
    """Fit an unpenalized logistic regression by Newton iteration."""
    coefficients = [0.0] * width
    for _ in range(50):
        information = [[0.0] * (i + 1) for i in range(width)]
        score = [0.0] * width
        log_likelihood = 0.0
        for features, outcome in zip(encoded, outcomes):
            linear = sum(coefficients[i] * value for i, value in features)
            probability = logistic(linear)
            weight = probability * (1 - probability)
            signed = linear if outcome else -linear
            log_likelihood -= max(0.0, -signed) + math.log1p(math.exp(-abs(signed)))
            for position, (i, value) in enumerate(features):
                score[i] += (outcome - probability) * value
                for j, other in features[:position + 1]:
                    information[i][j] += weight * value * other
        step, rank = solve_information(information, score)
        if max(map(abs, score)) < 1e-7:
            return coefficients, log_likelihood, rank
        coefficients = [coefficient + delta for coefficient, delta in zip(coefficients, step)]
    raise RuntimeError("Churn model did not converge")


def compare_payments(rows, predictors):
    complete = [row for row in rows if all(row[name] is not None for name in predictors)]
    controls = [name for name in predictors if name != PAYMENT]
    encoded, width = design(complete, controls)
    outcomes = [row[OUTCOME] == "Yes" for row in complete]
    methods = sorted({row[PAYMENT] for row in complete})
    offsets = {method: width + i for i, method in enumerate(methods[1:])}
    full = [features + ([(offsets[row[PAYMENT]], 1.0)] if row[PAYMENT] in offsets else [])
            for features, row in zip(encoded, complete)]
    _, reduced_ll, reduced_rank = fit(encoded, outcomes, width)
    coefficients, full_ll, full_rank = fit(full, outcomes, width + len(offsets))

    # For four methods, the likelihood-ratio test has three degrees of freedom.
    if full_rank - reduced_rank != 3:
        raise RuntimeError("Expected three independent payment method contrasts")
    statistic = max(0.0, 2 * (full_ll - reduced_ll))
    root = math.sqrt(statistic / 2)
    p_value = math.erfc(root) + 2 * root * math.exp(-root * root) / math.sqrt(math.pi)

    base_scores = [sum(coefficients[i] * value for i, value in features)
                   for features in encoded]
    adjusted = {}
    for method in methods:
        shift = coefficients[offsets[method]] if method in offsets else 0.0
        adjusted[method] = sum(logistic(score + shift) for score in base_scores) / len(complete)

    print("\n2. Is payment method associated with churn after accounting for other factors?")
    evidence = ("Payment method was associated with churn"
                if p_value < 0.05 else "The model found no clear association")
    print(f"   {evidence} after adjustment (overall p = {p_value:.2g}).")
    print("   Estimated churn using the same mix of customer profiles for every method:")
    for method, rate in sorted(adjusted.items(), key=lambda item: item[1], reverse=True):
        print(f"   {method.replace('_', ' ').capitalize():30} {rate:5.1%}")
    highest = max(adjusted, key=adjusted.get)
    lowest = min(adjusted, key=adjusted.get)
    gap = 100 * (adjusted[highest] - adjusted[lowest])
    print(f"   {highest.replace('_', ' ').capitalize()} had the highest estimate, "
          f"{gap:.1f} percentage points above {lowest.replace('_', ' ')}.")
    print(f"   The model used {len(complete):,} customers and all recorded customer factors")
    print("   except account ID. It grouped customers in months zero and one together.")
    if len(complete) != len(rows):
        print(f"   It left out {len(rows) - len(complete):,} customers with missing information.")
    print("   The association may reflect unmeasured differences between customers.")


def main():
    rows, predictors = read_data()
    describe_fiber(rows)
    compare_payments(rows, predictors)


if __name__ == "__main__":
    main()
