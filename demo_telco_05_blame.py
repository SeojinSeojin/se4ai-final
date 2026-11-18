"""Describe fiber churn and estimate the adjusted payment-method association."""

from math import exp, log1p, sqrt
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
PAYMENT = "paymentMethod"
REFERENCE = "Electronic_check"


def fiber_profile(rows):
    fiber = [row for row in rows if row["internetService"] == "Fiber_optic"]
    left = [row for row in fiber if row["churn"] == "Yes"]
    stayed = [row for row in fiber if row["churn"] == "No"]
    traits = [
        ("Month-to-month contract", "contract", lambda x: x == "Month_to_month"),
        ("First year of service", "tenure", lambda x: x <= 12),
        ("No tech support add-on", "techSupport", lambda x: x == "No"),
        ("No online security add-on", "onlineSecurity", lambda x: x == "No"),
        ("Electronic check", PAYMENT, lambda x: x == REFERENCE),
        ("Paperless billing", "paperlessBilling", lambda x: x == "Yes"),
        ("No online backup", "onlineBackup", lambda x: x == "No"),
    ]

    def share(group, field, matches):
        values = [row[field] for row in group if row[field] != "?"]
        return sum(matches(value) for value in values) / len(values)

    comparisons = []
    for label, field, matches in traits:
        a, b = share(left, field, matches), share(stayed, field, matches)
        comparisons.append((a - b, label, a, b))

    print("1. What do fiber customers who leave have in common?")
    print(f"   {len(left):,} of {len(fiber):,} fiber customers left ({len(left)/len(fiber):.1%}).")
    print(f"   {'Customer trait':<29} {'Left':>7} {'Stayed':>7} {'Gap':>9}")
    for gap, label, a, b in sorted(comparisons, reverse=True):
        print(f"   {label:<29} {a:7.1%} {b:7.1%} {100*gap:+6.1f} pp")
    print("   The largest gaps among these traits point to month-to-month")
    print("   customers and customers in their first year as groups to examine")
    print("   for a low-cost retention pilot.")


def design(rows, columns):
    """Build sparse predictor vectors with reference-level coding."""
    features = []
    payment_indices = {}
    size = 1  # Intercept
    for col in columns:
        name = col.txt
        values = [row[name] for row in rows]
        if isinstance(col, ezr.Num):
            # SeniorCitizen is a 0/1 flag. Scale the dollar amounts.
            if name == "TotalCharges-":
                values = [log1p(value) for value in values]
            low, high = min(values), max(values)
            if high > low:
                features.append([[(size, (value - low) / (high - low))]
                                 for value in values])
                size += 1
            continue

        if name == "tenure":
            # Pool the 11 zero-month accounts with one-month accounts.
            values = [max(1, value) for value in values]
        elif name == "multipleLines":
            # Phone service already identifies accounts with no phone line.
            values = ["No" if value == "No_phone_service" else value for value in values]
        else:
            # Internet service already identifies accounts without internet.
            values = ["No" if value == "No_internet_service" else value for value in values]

        levels = sorted(set(values))
        reference = REFERENCE if name == PAYMENT else levels[0]
        indices = {level: size + index for index, level in
                   enumerate(level for level in levels if level != reference)}
        if name == PAYMENT:
            payment_indices = {reference: None, **indices}
        features.append([[(indices[value], 1.0)] if value in indices else []
                         for value in values])
        size += len(indices)

    vectors = [[(0, 1.0)] + [term for group in groups for term in group]
               for groups in zip(*features)]
    return vectors, size, payment_indices


def probability(score):
    odds = exp(-abs(score))
    return 1 / (1 + odds) if score >= 0 else odds / (1 + odds)


def factor(matrix):
    """Cholesky factor of the lower triangle of the information matrix."""
    lower = [[0.0] * len(row) for row in matrix]
    for i, row in enumerate(matrix):
        for j in range(i + 1):
            entry = row[j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            lower[i][j] = sqrt(entry) if i == j else entry / lower[j][j]
    return lower


def solve(lower, rhs):
    """Solve L Lᵀ x = rhs."""
    size = len(rhs)
    forward = [0.0] * size
    for i, row in enumerate(lower):
        forward[i] = (rhs[i] - sum(row[j] * forward[j] for j in range(i))) / row[i]
    result = [0.0] * size
    for i in reversed(range(size)):
        result[i] = (forward[i] - sum(lower[j][i] * result[j]
                                     for j in range(i + 1, size))) / lower[i][i]
    return result


def fit(vectors, outcomes, size):
    """Fit a logistic regression with Newton steps."""
    coefficients = [0.0] * size
    for _ in range(30):
        gradient = [0.0] * size
        information = [[0.0] * (i + 1) for i in range(size)]
        for vector, outcome in zip(vectors, outcomes):
            risk = probability(sum(coefficients[i] * x for i, x in vector))
            residual = outcome - risk
            weight = risk * (1 - risk)
            for position, (i, x) in enumerate(vector):
                gradient[i] += residual * x
                for j, y in vector[:position + 1]:
                    information[i][j] += weight * x * y
        lower = factor(information)
        step = solve(lower, gradient)
        if max(map(abs, step)) < 1e-7:
            return coefficients, lower
        coefficients = [value + change for value, change in zip(coefficients, step)]
    raise RuntimeError("The payment model did not converge")


def payment_analysis(rows, columns):
    all_count = len(rows)
    rows = [row for row in rows if all(row[col.txt] != "?" for col in columns)]
    vectors, size, methods = design(rows, columns)
    coefficients, lower = fit(vectors, [row["churn"] == "Yes" for row in rows], size)
    payment_columns = {i for i in methods.values() if i is not None}
    baseline_scores = [sum(coefficients[i] * x for i, x in vector if i not in payment_columns)
                       for vector in vectors]

    print()
    print("2. Does payment method still matter after accounting for other factors?")
    print(f"   The model compares payment methods across the same mix of {len(rows):,}")
    print("   customers, accounting for recorded demographics, tenure, services,")
    print("   contract, billing preferences and monthly and total charges.")
    if len(rows) < all_count:
        print(f"   {all_count - len(rows):,} accounts had missing model inputs.")
    print(f"   {'Payment method':<30} {'Adjusted churn':>14}   Odds vs. e-check (95% CI)")
    labels = {
        REFERENCE: "Electronic check",
        "Mailed_check": "Mailed check",
        "Bank_transfer_(automatic)": "Automatic bank transfer",
        "Credit_card_(automatic)": "Automatic credit card",
    }
    for method, index in methods.items():
        effect = 0.0 if index is None else coefficients[index]
        rate = sum(probability(score + effect) for score in baseline_scores) / len(rows)
        comparison = "Reference"
        if index is not None:
            unit = [float(i == index) for i in range(size)]
            margin = 1.96 * sqrt(solve(lower, unit)[index])
            comparison = f"{exp(effect):.2f} ({exp(effect - margin):.2f}–{exp(effect + margin):.2f})"
        print(f"   {labels[method]:<30} {rate:14.1%}   {comparison}")

    print("   Electronic check is associated with higher churn than each other")
    print("   method after adjustment. These account records cannot establish")
    print("   whether switching payment methods would reduce churn.")


def main():
    source = iter(ezr.csv(str(DATA)))
    names = next(source)
    # Identify the outcome and ignore the unique account identifier in ezr.
    header = ["customerIDX" if name == "customerID" else
              "churn!" if name == "churn" else name for name in names]
    table = ezr.Tbl(row for row in [header, *source])
    rows = [dict(zip(names, row)) for row in table.rows
            if row[names.index("churn")] in ("Yes", "No")]
    # Include charge goals as controls for this question.
    columns = [col for col in table.cols.values() if col.txt != "churn!"]
    fiber_profile(rows)
    payment_analysis(rows, columns)


if __name__ == "__main__":
    main()
