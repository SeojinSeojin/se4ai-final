"""Profile fiber customers who left and estimate adjusted churn by payment method."""

from collections import Counter, defaultdict
from math import exp
from statistics import mean, median, pstdev

from demo_telco_01_remember import DATA, read_customers, readable
from demo_telco_03_remember import churn_summary, observed_rate


PAYMENT = "paymentMethod"
CHURN = "churn"
FIBER_TRAITS = (
    ("contract", "Month_to_month", "Month-to-month contract"),
    ("techSupport", "No", "No tech support"),
    ("onlineSecurity", "No", "No online security"),
    (PAYMENT, "Electronic_check", "Pay by electronic check"),
)


def describe_fiber(customers):
    print("1. What do fiber customers who leave tend to have in common?")
    fiber = [row for row in customers if row["internetService"] == "Fiber_optic"]
    groups = [[row for row in fiber if row[CHURN] == outcome] for outcome in ("Yes", "No")]
    if not all(groups):
        print("  Too few fiber customers with known outcomes to compare.")
        return

    print(f"  Fiber churn was {churn_summary(Counter(row[CHURN] for row in fiber))}.")
    print("  Among fiber customers who left vs. those who stayed:")
    tenure = [[int(row["tenure"]) for row in group if row["tenure"] is not None]
              for group in groups]
    if all(tenure):
        left, stayed = map(median, tenure)
        print(f"    Median time with the company: {left:g} vs. {stayed:g} months")
    for column, value, label in FIBER_TRAITS:
        shares = [[row[column] == value for row in group if row[column] is not None]
                  for group in groups]
        if all(shares):
            left, stayed = map(mean, shares)
            print(f"    {label}: {left:.1%} vs. {stayed:.1%}")


def predictors(rows, controls, methods):
    """Yield centered numeric columns and indicators for categorical controls."""
    for name in controls:
        values = [row[name] for row in rows]
        if name[0].isupper() or name == "tenure":
            numbers = list(map(float, values))
            center, scale = mean(numbers), pstdev(numbers)
            if scale:
                yield [(value - center) / scale for value in numbers]
        else:
            for level in sorted(set(values))[1:]:
                yield [float(value == level) for value in values]
    for method in methods[1:]:
        yield [float(row[PAYMENT] == method) for row in rows]


def probability(score):
    return 1 / (1 + exp(-score))


def solve(matrix, rhs):
    """Solve a positive-definite linear system by elimination."""
    size = len(rhs)
    for i in range(size):
        for j in range(i + 1, size):
            factor = matrix[j][i] / matrix[i][i]
            for k in range(i + 1, size):
                matrix[j][k] -= factor * matrix[i][k]
            rhs[j] -= factor * rhs[i]
    solution = [0.0] * size
    for i in reversed(range(size)):
        remainder = sum(matrix[i][j] * solution[j] for j in range(i + 1, size))
        solution[i] = (rhs[i] - remainder) / matrix[i][i]
    return solution


def fit_logistic(columns, outcomes):
    """Fit logistic regression with an L2 penalty of 1 on the slopes."""
    weights = [0.0] * len(columns)
    scores = [0.0] * len(outcomes)
    for _ in range(30):
        fitted = list(map(probability, scores))
        residuals = [y - p for y, p in zip(outcomes, fitted)]
        variances = [p * (1 - p) for p in fitted]
        gradient = []
        hessian = []
        for i, column in enumerate(columns):
            penalty = float(i != 0)
            gradient.append(sum(x * r for x, r in zip(column, residuals))
                            - penalty * weights[i])
            weighted = [x * v for x, v in zip(column, variances)]
            hessian.append([
                hessian[j][i] if j < i else
                sum(x * z for x, z in zip(weighted, other)) + (penalty if i == j else 0)
                for j, other in enumerate(columns)
            ])
        step = solve(hessian, gradient)
        if max(map(abs, step)) < 1e-6:
            return scores, weights
        weights = [weight + change for weight, change in zip(weights, step)]
        scores = [sum(x * weight for x, weight in zip(row, weights)) for row in zip(*columns)]
    raise RuntimeError("The adjusted churn model did not converge.")


def compare_payment(customers):
    print("\n2. Does payment method matter after accounting for other customer details?")
    if not customers:
        print("  No known churn outcomes.")
        return
    controls = [name for name in customers[0] if name not in {CHURN, PAYMENT, "customerID"}]
    rows = [row for row in customers if all(row[name] is not None for name in (*controls, PAYMENT))]
    observed = defaultdict(Counter)
    for row in rows:
        observed[row[PAYMENT]][row[CHURN]] += 1
    methods = sorted(observed)
    outcomes = [row[CHURN] == "Yes" for row in rows]
    if len(methods) < 2 or len(set(outcomes)) < 2:
        print("  Too few complete records to estimate the adjusted difference.")
        return

    columns = [[1.0] * len(rows), *predictors(rows, controls, methods)]
    scores, weights = fit_logistic(columns, outcomes)
    offsets = dict(zip(methods, [0.0, *weights[-(len(methods) - 1):]]))
    baseline = [score - offsets[row[PAYMENT]] for score, row in zip(scores, rows)]
    adjusted = {method: mean(probability(score + offset) for score in baseline)
                for method, offset in offsets.items()}

    print(f"  Using {len(rows):,} complete records ({len(customers) - len(rows):,} excluded "
          "for missing details).")
    print("  A logistic model accounts for every recorded customer detail except the ID.")
    print("  Adjusted rates use the same mix of customers for each payment method.")
    for method in sorted(methods, key=adjusted.get, reverse=True):
        print(f"    {readable(method)}: {adjusted[method]:.1%} adjusted, "
              f"{observed_rate(observed[method]):.1%} observed "
              f"({observed[method].total():,} customers)")

    highest = max(adjusted, key=adjusted.get)
    lowest = min(adjusted, key=adjusted.get)
    gap = 100 * (adjusted[highest] - adjusted[lowest])
    print(f"  The model estimates a spread of {gap:.1f} percentage points across payment methods.")
    print("  Changing how a customer pays would need to be tested to see whether it reduces churn.")


def main():
    customers = [row for _, row in read_customers(DATA) if row[CHURN] in ("Yes", "No")]
    describe_fiber(customers)
    compare_payment(customers)


if __name__ == "__main__":
    main()
