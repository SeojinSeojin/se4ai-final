"""Describe fiber churn and estimate adjusted churn rates by payment method."""

from collections import Counter
from math import log1p, tanh
from statistics import mean, median, pstdev

from demo_marketing_01_remember import read_moot
from demo_telco_01_remember import DATA, SEGMENTS, display
from demo_telco_03_remember import print_rate

PAYMENT = "paymentMethod"


def print_fiber_profile(rows):
    fiber = [row for row in rows if row["internetService"] == "Fiber_optic"]
    left = [row for row in fiber if row["churn"] == "Yes"]
    stayed = [row for row in fiber if row["churn"] == "No"]
    print("What do fiber customers who leave tend to have in common?")
    print_rate("Fiber customers", Counter(row["churn"] for row in fiber))
    if not left or not stayed:
        return

    for field, label, convert in (
        ("tenure", "Median time as a customer", lambda value: f"{value:g} months"),
        ("MonthlyCharges-", "Median monthly bill", lambda value: f"${value:,.2f}"),
    ):
        medians = [median(float(row[field]) for row in group if row[field] is not None)
                   for group in (left, stayed)]
        print(f"  {label} | {convert(medians[0])} for leavers vs {convert(medians[1])} for stayers")

    profiles = []
    for field, label in SEGMENTS.items():
        if field not in fiber[0] or field == "internetService":
            continue
        counts = [Counter(row[field] for row in group if row[field] is not None)
                  for group in (left, stayed)]
        if not all(counts):
            continue
        value, count = counts[0].most_common(1)[0]
        share = count / sum(counts[0].values())
        retained_share = counts[1][value] / sum(counts[1].values())
        if share >= 0.5 and share > retained_share:
            profiles.append((share - retained_share, label, value, share, retained_share))

    print("  Biggest gaps among traits shared by at least half of fiber leavers")
    for _, label, value, share, retained_share in sorted(profiles, reverse=True)[:5]:
        print(f"  {label} ({display(value)}) | {share:.0%} of leavers vs "
              f"{retained_share:.0%} of stayers")


def probability(log_odds):
    return (1 + tanh(log_odds / 2)) / 2


def solve(matrix, vector):
    """Solve the positive-definite Newton system by Gaussian elimination."""
    size = len(vector)
    for j in range(size):
        for i in range(j + 1, size):
            factor = matrix[i][j] / matrix[j][j]
            vector[i] -= factor * vector[j]
            for k in range(j + 1, size):
                matrix[i][k] -= factor * matrix[j][k]
    result = [0.0] * size
    for i in reversed(range(size)):
        result[i] = (vector[i] - sum(matrix[i][j] * result[j]
                                     for j in range(i + 1, size))) / matrix[i][i]
    return result


def fit(columns, outcomes):
    """Fit logistic regression with a small ridge penalty on the slopes."""
    features = [[] for _ in outcomes]
    for j, column in enumerate(columns):
        for i, value in column:
            features[i].append((j, value))
    size = len(columns)
    coefficients = [0.0] * size
    for _ in range(30):
        scores = [sum(coefficients[j] * value for j, value in row) for row in features]
        gradient = [0.0] + [-value for value in coefficients[1:]]
        curvature = [[0.0] * size for _ in columns]
        for j in range(1, size):
            curvature[j][j] = 1.0
        for row, outcome, score in zip(features, outcomes, scores):
            p = probability(score)
            for j, value in row:
                gradient[j] += value * (outcome - p)
                weight = value * p * (1 - p)
                for k, other in row:
                    curvature[j][k] += weight * other
        step = solve(curvature, gradient)
        if max(map(abs, step)) < 0.000001:
            return coefficients, scores
        coefficients = [value + change for value, change in zip(coefficients, step)]
    raise RuntimeError("Payment model did not converge")


def print_payment_analysis(rows):
    fields = [field for field in rows[0] if field not in ("customerID", "churn")]
    complete = [row for row in rows if all(row[field] is not None for field in fields)]
    columns = [[(i, 1.0) for i in range(len(complete))]]
    payment_columns = {}
    for field in fields:
        values = [row[field] for row in complete]
        if field[0].isupper() or field == "tenure":
            values = list(map(float, values))
            terms = [values]
            if field == "tenure":
                terms.append(list(map(log1p, values)))
            for term in terms:
                center, scale = mean(term), pstdev(term)
                if scale:
                    columns.append([(i, (value - center) / scale)
                                    for i, value in enumerate(term)])
        else:
            for level in sorted(set(values)):
                if field == PAYMENT:
                    payment_columns[level] = len(columns)
                columns.append([(i, 1.0) for i, value in enumerate(values) if value == level])

    coefficients, scores = fit(columns, [row["churn"] == "Yes" for row in complete])
    base_scores = [score - coefficients[payment_columns[row[PAYMENT]]]
                   for score, row in zip(scores, complete)]
    rates = sorted((mean(probability(score + coefficients[index]) for score in base_scores),
                    method) for method, index in payment_columns.items())

    print("\nDoes payment method influence churn after accounting for other factors?")
    print(f"Estimated churn by payment method across {len(complete):,} complete records.")
    print("The model holds recorded demographics, tenure, services, contract, billing "
          "preferences and charges fixed, and averages over the same customers for each method.")
    for rate, method in rates:
        print(f"  {display(method)} | {rate:.1%}")
    high_rate, high_method = rates[-1]
    low_rate, low_method = rates[0]
    print(f"{display(high_method)} had the highest adjusted churn, "
          f"{100 * (high_rate - low_rate):.1f} percentage points above "
          f"{display(low_method).lower()}.")
    print("Payment method is associated with churn in this model. These records alone "
          "cannot tell us whether switching payment methods would reduce churn.")


def main():
    rows = [row for _, row in read_moot(DATA) if row["churn"] in ("Yes", "No")]
    print_fiber_profile(rows)
    print_payment_analysis(rows)


if __name__ == "__main__":
    main()
