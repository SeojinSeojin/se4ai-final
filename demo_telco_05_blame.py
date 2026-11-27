"""Describe fiber churn and compare payment methods at the same customer mix."""

from collections import defaultdict
from math import exp
from statistics import mean, median, pstdev

from demo_marketing_01_remember import read_moot
from demo_telco_01_remember import DATA, tenure_group


PAYMENT = "paymentMethod"
PAYMENT_LABELS = {
    "Bank_transfer_(automatic)": "Automatic bank transfer",
    "Credit_card_(automatic)": "Automatic credit card",
    "Electronic_check": "Electronic check",
    "Mailed_check": "Mailed check",
}


def fiber_profile(customers):
    fiber = [row for row in customers if row["internetService"] == "Fiber_optic"]
    left = [row for row in fiber if row["churn"] == "Yes"]
    stayed = [row for row in fiber if row["churn"] == "No"]
    print("What do fiber customers who leave tend to have in common?")
    print(f"  {len(left):,} of {len(fiber):,} fiber customers left ({len(left) / len(fiber):.1%}).")
    print("  Fiber customers who left vs. those who stayed:")
    for label, column, value in (
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("In their first 12 months", "tenure", "First 12 months"),
        ("No tech support plan", "techSupport", "No"),
        ("No online security plan", "onlineSecurity", "No"),
        ("Paid by electronic check", PAYMENT, "Electronic_check"),
    ):
        shares = []
        for group in (left, stayed):
            values = [row[column] for row in group if row[column] is not None]
            if column == "tenure":
                values = [tenure_group(int(months)) for months in values]
            shares.append(mean(observed == value for observed in values))
        print(f"    {label}: {shares[0]:.1%} vs. {shares[1]:.1%}")
    bills = [median(row["MonthlyCharges"] for row in group if row["MonthlyCharges"] is not None)
             for group in (left, stayed)]
    print(f"    Median monthly bill: ${bills[0]:.2f} vs. ${bills[1]:.2f}")
    print("  For a small outreach budget, start with newer month-to-month fiber customers.")


def probability(score):
    return 1 / (1 + exp(-score))


def solve(matrix, right):
    """Solve the positive-definite Newton system by elimination."""
    for j, row in enumerate(matrix):
        for i in range(j + 1, len(matrix)):
            factor = matrix[i][j] / row[j]
            for k in range(j + 1, len(matrix)):
                matrix[i][k] -= factor * row[k]
            right[i] -= factor * right[j]
    solution = [0.0] * len(right)
    for j in reversed(range(len(right))):
        tail = sum(matrix[j][k] * solution[k] for k in range(j + 1, len(right)))
        solution[j] = (right[j] - tail) / matrix[j][j]
    return solution


def fit_logistic(columns, outcomes):
    """Fit a ridge logistic model with Newton's method."""
    design = [[] for _ in outcomes]
    for j, entries in enumerate(columns):
        for i, value in entries:
            design[i].append((j, value))
    size = len(columns)
    weights = [0.0] * size
    for _ in range(30):
        scores = [sum(weights[j] * value for j, value in row) for row in design]
        # A small penalty stabilizes correlated billing and service fields.
        gradient = [0.0] + [-weight for weight in weights[1:]]
        curvature = [[0.0] * size for _ in weights]
        for j in range(1, size):
            curvature[j][j] = 1.0
        for row, score, outcome in zip(design, scores, outcomes):
            predicted = probability(score)
            residual = outcome - predicted
            variance = predicted * (1 - predicted)
            for j, value in row:
                gradient[j] += value * residual
                weighted = value * variance
                for k, other in row:
                    curvature[j][k] += weighted * other
        step = solve(curvature, gradient)
        if max(map(abs, step)) < 0.00001:
            return weights, scores
        weights = [weight + change for weight, change in zip(weights, step)]
    raise RuntimeError("The payment model did not converge")


def payment_comparison(customers):
    features = [name for name in customers[0] if name not in {"customerID", "churn"}]
    rows = [row for row in customers if all(row[name] is not None for name in features)]
    outcomes = [row["churn"] == "Yes" for row in rows]
    columns = [[(i, 1.0) for i in range(len(rows))]]
    payment_terms = {}
    for name in features:
        values = [row[name] for row in rows]
        if name in {"tenure", "MonthlyCharges", "TotalCharges"}:
            values = list(map(float, values))
            center, scale = mean(values), pstdev(values)
            columns.append([(i, (value - center) / scale) for i, value in enumerate(values)])
        else:
            groups = defaultdict(list)
            for i, value in enumerate(values):
                groups[value].append((i, 1.0))
            for level in sorted(groups)[1:]:
                if name == PAYMENT:
                    payment_terms[level] = len(columns)
                columns.append(groups[level])

    weights, scores = fit_logistic(columns, outcomes)
    effects = {method: weights[payment_terms[method]] if method in payment_terms else 0.0
               for method in PAYMENT_LABELS}
    baseline = [score - effects[row[PAYMENT]] for score, row in zip(scores, rows)]
    adjusted = {
        method: mean(probability(score + effect) for score in baseline)
        for method, effect in effects.items()
    }
    print("\nDoes payment method still matter after accounting for other customer details?")
    print(f"  The model uses {len(rows):,} complete records across all internet service types.")
    print(f"  It excludes {len(customers) - len(rows):,} records with missing customer details.")
    print("  It accounts for every recorded customer characteristic other than account ID,")
    print("  including contract, tenure, services, demographics and charges.")
    print("  For each payment method, the model estimates churn using the same customer mix:")
    for method in sorted(adjusted, key=adjusted.get, reverse=True):
        print(f"    {PAYMENT_LABELS[method]}: {adjusted[method]:.1%}")
    gap = adjusted["Electronic_check"] - adjusted["Bank_transfer_(automatic)"]
    print(f"  Electronic check is associated with {gap * 100:.1f} percentage points more")
    print("  churn than automatic bank transfer after adjustment. These records cannot")
    print("  tell us whether switching payment methods would make customers stay.")


def main():
    customers = [row for row in read_moot(DATA) if row["churn"] in ("Yes", "No")]
    fiber_profile(customers)
    payment_comparison(customers)


if __name__ == "__main__":
    main()
