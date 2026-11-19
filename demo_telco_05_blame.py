"""Describe fiber churn and estimate the adjusted association with payment method."""

from collections import defaultdict
from itertools import chain
from math import exp
from pathlib import Path
from random import Random
from statistics import mean, median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

PROFILE_LABELS = {
    ("contract", "Month_to_month"): "Month-to-month contract",
    ("onlineSecurity", "No"): "No online security",
    ("techSupport", "No"): "No tech support",
    ("onlineBackup", "No"): "No online backup",
    ("deviceProtection", "No"): "No device protection",
    ("paperlessBilling", "Yes"): "Paperless billing",
    ("paymentMethod", "Electronic_check"): "Pays by electronic check",
    ("partner", "No"): "No partner",
    ("dependents", "No"): "No dependents",
    ("SeniorCitizen", 1): "Senior citizen",
}


def fiber_profile(table, columns):
    fiber = [row for row in table.rows if row[columns["internetService"]] == "Fiber_optic"]
    churned = [row for row in fiber if row[columns["churn"]] == "Yes"]
    stayed = [row for row in fiber if row[columns["churn"]] == "No"]
    print("What do fiber customers who leave have in common?")
    print(f"  {len(churned):,} of {len(fiber):,} fiber customers left "
          f"({len(churned) / len(fiber):.1%}).")
    comparisons = []
    for (column, value), label in PROFILE_LABELS.items():
        at = columns[column]
        left, kept = [
            mean(row[at] == value for row in group if row[at] != "?")
            for group in (churned, stayed)
        ]
        comparisons.append((left - kept, label, left, kept))
    for _, label, left, kept in sorted(comparisons, reverse=True)[:6]:
        print(f"  {label}: {left:.0%} of those who left, {kept:.0%} of those who stayed.")
    at = columns["tenure"]
    left, kept = [median(row[at] for row in group if row[at] != "?")
                  for group in (churned, stayed)]
    print(f"  Median time as a customer: {left:g} months for those who left, "
          f"{kept:g} months for those who stayed.")


def features(row, columns):
    for col in columns:
        value = row[col.at]
        if isinstance(col, ezr.Sym) or value == "?":
            yield (col.at, value), 1.0
        else:
            scaled = (value - ezr.mid(col)) / (ezr.div(col) or 1.0)
            yield (col.at, "linear"), scaled
            yield (col.at, "quadratic"), scaled ** 2


def probability(score):
    return 1 / (1 + exp(-score)) if score >= 0 else exp(score) / (1 + exp(score))


def fit(rows, predictors, outcome):
    """Fit ridge logistic regression with cyclic coordinate Newton updates."""
    design = defaultdict(list)
    for i, row in enumerate(rows):
        design[None].append((i, 1.0))
        for key, value in features(row, predictors):
            design[key].append((i, value))

    targets = [row[outcome] == "Yes" for row in rows]
    scores = [0.0] * len(rows)
    probabilities = [0.5] * len(rows)
    weights = dict.fromkeys(design, 0.0)

    for _ in range(500):
        estimated_gain = 0.0
        for key, entries in design.items():
            penalty = 0.0 if key is None else 1.0
            slope = -penalty * weights[key]
            curvature = penalty
            for i, value in entries:
                p = probabilities[i]
                slope += value * (targets[i] - p)
                curvature += value * value * p * (1 - p)
            step = max(-1.0, min(1.0, slope / curvature))
            weights[key] += step
            estimated_gain += step * (slope - 0.5 * curvature * step)
            for i, value in entries:
                scores[i] += step * value
                probabilities[i] = probability(scores[i])
        if estimated_gain < 0.001:
            break
    else:
        raise RuntimeError("Churn model did not converge")
    return weights


def score(row, predictors, weights):
    return weights[None] + sum(weights.get(key, 0.0) * value
                               for key, value in features(row, predictors))


def payment_analysis(table, columns):
    payment = columns["paymentMethod"]
    outcome = columns["churn"]
    rows = [row for row in table.rows if row[payment] != "?"]
    Random(42).shuffle(rows)
    split = len(rows) * 4 // 5
    train, test = rows[:split], rows[split:]
    training_table = ezr.clone(table, train)
    controls = [col for col in training_table.cols.values() if col.at not in (payment, outcome)]
    with_payment = controls + [training_table.cols[payment]]
    adjusted = fit(train, with_payment, outcome)
    baseline = fit(train, controls, outcome)
    base_scores = [score(row, controls, adjusted) for row in test]
    methods = sorted({row[payment] for row in train})
    rates = {
        method: mean(probability(base + adjusted[(payment, method)]) for base in base_scores)
        for method in methods
    }
    baseline_error = mean(
        (probability(score(row, controls, baseline)) - (row[outcome] == "Yes")) ** 2
        for row in test
    )
    adjusted_error = mean(
        (probability(base + adjusted.get((payment, row[payment]), 0.0))
         - (row[outcome] == "Yes")) ** 2
        for row, base in zip(test, base_scores)
    )

    print("\nDoes payment method matter after accounting for other customer details?")
    highest = max(rates, key=rates.get)
    lowest = min(rates, key=rates.get)
    print(f"  {highest.replace('_', ' ').capitalize()} had the highest adjusted churn rate, "
          f"{100 * (rates[highest] - rates[lowest]):.1f} percentage points above "
          f"{lowest.replace('_', ' ')}.")
    print("  Estimated churn for the same mix of customers under each payment method:")
    for method in sorted(rates, key=rates.get, reverse=True):
        print(f"    {method.replace('_', ' ').capitalize()}: {rates[method]:.1%}")
    print(f"  On {len(test):,} held-out customers, average squared prediction error "
          f"(lower is better) was {baseline_error:.4f} without payment method "
          f"and {adjusted_error:.4f} with it.")
    print("  The model accounts for all recorded customer details except the account ID, "
          "including tenure, services, contract, and charges.")
    print("  These are associations. The data cannot tell us whether asking customers "
          "to switch payment methods would reduce churn.")


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    columns = {name: at for at, name in enumerate(header)}
    header[columns["customerID"]] += "X"  # A unique identifier carries no customer detail.
    churn = columns["churn"]
    rows = (["?" if value == "" else value for value in row]
            for row in source if row[churn] in ("Yes", "No"))
    table = ezr.Tbl(chain([header], rows))
    fiber_profile(table, columns)
    payment_analysis(table, columns)


if __name__ == "__main__":
    main()
