"""Describe fiber churn and estimate the adjusted payment-method association."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUTCOME = "churn"
PAYMENT = "paymentMethod"
RIDGE = 5.0


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = [
            name for name in reader.fieldnames
            if not name.endswith("X") and name != "customerID"
        ]
        return [
            {name: row[name].strip() or "?" for name in columns}
            for row in reader if row[OUTCOME].strip() in {"Yes", "No"}
        ]


def churn_rate(customers):
    return mean(row[OUTCOME] == "Yes" for row in customers)


def profile_fiber(customers):
    fiber = [row for row in customers if row["internetService"] == "Fiber_optic"]
    left = [row for row in fiber if row[OUTCOME] == "Yes"]
    stayed = [row for row in fiber if row[OUTCOME] == "No"]
    print("1. What do fiber customers who leave have in common?")
    print(f"{len(left):,} of {len(fiber):,} fiber customers left "
          f"({churn_rate(fiber):.1%}).")
    print(f"{'Customer characteristic':<36} {'Left':>8} {'Stayed':>8}")
    factors = [
        ("Month-to-month contract", "contract", {"Month_to_month"}),
        ("First year of service", "tenure", {str(month) for month in range(13)}),
        ("No online security", "onlineSecurity", {"No"}),
        ("No tech support", "techSupport", {"No"}),
        ("No online backup", "onlineBackup", {"No"}),
        ("Pays by electronic check", PAYMENT, {"Electronic_check"}),
        ("Uses paperless billing", "paperlessBilling", {"Yes"}),
    ]
    for label, field, values in factors:
        shares = [
            mean(row[field] in values for row in group if row[field] != "?")
            for group in (left, stayed)
        ]
        print(f"{label:<36} {shares[0]:>8.1%} {shares[1]:>8.1%}")
    print("The columns show how common each trait was in each group. "
          "These traits can overlap.")


def feature_columns(customers):
    """Build sparse columns of (row index, value) for adjustment."""
    yield [(i, 1.0) for i in range(len(customers))]
    for name in customers[0]:
        if name in {OUTCOME, PAYMENT}:
            continue
        values = [row[name] for row in customers]
        if name[0].isupper():
            known = [float(value) for value in values if value != "?"]
            if known:
                center, scale = mean(known), pstdev(known) or 1.0
                yield [
                    (i, (float(value) - center) / scale)
                    for i, value in enumerate(values) if value != "?"
                ]
            if "?" in values:
                yield [(i, 1.0) for i, value in enumerate(values) if value == "?"]
        else:
            # Keep symbolic tenure as recorded, with one indicator per level.
            groups = defaultdict(list)
            for i, value in enumerate(values):
                groups[value].append((i, 1.0))
            yield from groups.values()


def logistic(value):
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def fit_logistic(columns, outcomes):
    """Fit an L2-regularized logistic regression by coordinate updates."""
    coefficients = [0.0] * len(columns)
    scores = [0.0] * len(outcomes)
    probabilities = [0.5] * len(outcomes)
    for _ in range(1500):
        largest_step = 0.0
        for j, column in enumerate(columns):
            penalty = RIDGE if j else 0.0
            gradient = -penalty * coefficients[j]
            curvature = penalty
            for i, value in column:
                probability = probabilities[i]
                gradient += value * (outcomes[i] - probability)
                curvature += value * value * probability * (1.0 - probability)
            step = max(-1.0, min(1.0, gradient / curvature))
            coefficients[j] += step
            largest_step = max(largest_step, abs(step))
            for i, value in column:
                scores[i] += step * value
                probabilities[i] = logistic(scores[i])
        if largest_step < 1e-5:
            return coefficients, scores
    raise RuntimeError("The churn model did not converge.")


def compare_payments(customers):
    print("\n2. Does payment method matter after accounting for other factors?")
    by_payment = defaultdict(list)
    for i, row in enumerate(customers):
        by_payment[row[PAYMENT]].append(i)
    methods = sorted(by_payment)
    columns = list(feature_columns(customers))
    columns.extend([(i, 1.0) for i in by_payment[method]] for method in methods)
    outcomes = [row[OUTCOME] == "Yes" for row in customers]
    coefficients, scores = fit_logistic(columns, outcomes)
    payment_effects = dict(zip(methods, coefficients[-len(methods):]))
    base_scores = [
        score - payment_effects[row[PAYMENT]]
        for score, row in zip(scores, customers)
    ]
    labels = {
        "Electronic_check": "Electronic check",
        "Mailed_check": "Mailed check",
        "Bank_transfer_(automatic)": "Automatic bank transfer",
        "Credit_card_(automatic)": "Automatic credit card",
        "?": "Missing payment method",
    }
    adjusted = {
        method: mean(logistic(score + payment_effects[method]) for score in base_scores)
        for method in methods if method != "?"
    }

    print(f"{'Payment method':<27} {'Customers':>10} {'Observed':>10} {'Adjusted':>10}")
    for method, rate in sorted(adjusted.items(), key=lambda pair: -pair[1]):
        group = by_payment[method]
        observed = mean(outcomes[i] for i in group)
        print(f"{labels[method]:<27} {len(group):>10,} {observed:>10.1%} {rate:>10.1%}")
    highest = max(adjusted, key=adjusted.get)
    lowest = min(adjusted, key=adjusted.get)
    difference = 100 * (adjusted[highest] - adjusted[lowest])
    print(f"{labels[highest]} had the highest adjusted churn estimate, "
          f"{difference:.1f} percentage points above {labels[lowest].lower()}.")
    print("Adjusted rates come from a logistic model that accounts for every "
          "recorded customer characteristic except the customer ID. Each rate "
          "uses the same customer mix, changing only the payment method in the model.")
    print("Payment method is associated with churn in this dataset. "
          "A small randomized test could show whether encouraging customers "
          "to switch payment methods actually reduces churn.")


if __name__ == "__main__":
    customers = load_customers()
    profile_fiber(customers)
    compare_payments(customers)
