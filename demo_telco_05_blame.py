"""Describe fiber churn and compare payment methods on the same customer mix."""

from collections import Counter
from math import exp
from pathlib import Path
from statistics import mean, median

import ezr
from demo_marketing_03_certify import compare
from demo_telco_01_remember import label


def fiber_profile(rows, columns):
    internet, churn = (columns[name] for name in ("internetService", "churn"))
    fiber = [row for row in rows if row[internet] == "Fiber_optic"]
    left = sum(row[churn] == "Yes" for row in fiber)
    print("What do fiber customers who leave have in common?")
    print(f"{left:,} of {len(fiber):,} fiber customers left ({left / len(fiber):.1%}).")
    print("Fiber customers who left vs. fiber customers who stayed:")
    for name, value, title in (
        ("tenure", None, "Median time as a customer"),
        ("contract", "Month_to_month", "Month-to-month contract"),
        ("onlineSecurity", "No", "No online security"),
        ("techSupport", "No", "No tech support"),
        ("paymentMethod", "Electronic_check", "Paid by electronic check"),
    ):
        departed, stayed = compare(fiber, lambda row: row[churn] == "Yes", columns[name])
        if value is None:
            print(f"- {title} — {median(departed):g} vs. {median(stayed):g} months.")
        else:
            print(f"- {title} — {departed.count(value) / len(departed):.1%} vs. "
                  f"{stayed.count(value) / len(stayed):.1%}.")


def probability(log_odds):
    return 1 / (1 + exp(-max(-700, min(700, log_odds))))


def fit_logistic(examples, size):
    """Fit an additive logistic model with a small ridge penalty on the slopes."""
    weights = [0.0] * size
    penalty = 1.0  # Stabilizes estimates for overlapping service indicators.
    for _ in range(30):
        gradient = [0.0] + [-penalty * weight for weight in weights[1:]]
        curvature = [[0.0] * size for _ in weights]
        for i in range(1, size):
            curvature[i][i] = penalty
        for features, outcome in examples:
            p = probability(sum(weights[i] * value for i, value in features))
            for end, (i, value) in enumerate(features, 1):
                gradient[i] += value * (outcome - p)
                scale = value * p * (1 - p)
                for j, other in features[:end]:
                    curvature[i][j] += scale * other

        # Eliminate the Newton system using its lower triangle.
        for i in range(size):
            for j in range(i + 1, size):
                factor = curvature[j][i] / curvature[i][i]
                gradient[j] -= factor * gradient[i]
                for k in range(i + 1, j + 1):
                    curvature[j][k] -= factor * curvature[k][i]
        step = [0.0] * size
        for i in reversed(range(size)):
            step[i] = (gradient[i] - sum(curvature[j][i] * step[j]
                                         for j in range(i + 1, size))) / curvature[i][i]
            weights[i] += step[i]
        if max(map(abs, step)) < 1e-7:
            return weights
    raise RuntimeError("The payment adjustment model did not converge")


def payment_comparison(rows, columns):
    payment, churn = (columns[name] for name in ("paymentMethod", "churn"))
    rows = [row for row in rows if row[payment] != "?"]
    profiles = [[(0, 1.0)] for _ in rows]
    size = 1
    for name, index in columns.items():
        if name in {"customerID", "paymentMethod", "churn"} or name.endswith("X"):
            continue
        values = [row[index] for row in rows]
        summary = ezr.adds((v for v in values if v != "?"), ezr.Col(name))
        if isinstance(summary, ezr.Num):
            if summary.sd:
                for features, value in zip(profiles, values):
                    if value != "?":
                        features.append((size, (value - summary.mu) / summary.sd))
                size += 1
            levels = {"?"} & set(values)
        else:
            levels = set(values) - {ezr.mid(summary)}
        for level in sorted(levels, key=str):
            for features, value in zip(profiles, values):
                if value == level:
                    features.append((size, 1.0))
            size += 1

    methods = sorted({row[payment] for row in rows})
    offsets = {method: size + i for i, method in enumerate(methods[1:])}
    examples = [(features + ([(offsets[row[payment]], 1.0)] if row[payment] in offsets else []),
                 row[churn] == "Yes") for features, row in zip(profiles, rows)]
    weights = fit_logistic(examples, size + len(offsets))
    scores = [sum(weights[i] * value for i, value in features) for features in profiles]
    adjusted = {method: mean(probability(score + (weights[offsets[method]]
                                                  if method in offsets else 0))
                             for score in scores) for method in methods}
    counts = Counter(row[payment] for row in rows)
    departures = Counter(row[payment] for row in rows if row[churn] == "Yes")

    print("\nDoes payment method matter after accounting for other customer details?")
    print(f"Across {len(rows):,} customers, the model estimates churn for each payment")
    print("method using the same mix of demographics, tenure, plans, services and bills.")
    for method in sorted(methods, key=adjusted.get, reverse=True):
        print(f"- {label(method)} — {adjusted[method]:.1%} adjusted, "
              f"{departures[method] / counts[method]:.1%} observed.")
    highest, lowest = max(adjusted, key=adjusted.get), min(adjusted, key=adjusted.get)
    gap = 100 * (adjusted[highest] - adjusted[lowest])
    print(f"{label(highest)} had the highest adjusted churn estimate, {gap:.1f} percentage")
    print(f"points above {label(lowest).lower()}. This is an association in the records.")
    print("Whether switching a customer's payment method would reduce churn remains unknown.")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    columns = {name: index for index, name in enumerate(next(source))}
    rows = [row for row in source if row[columns["churn"]] in ("Yes", "No")]
    fiber_profile(rows, columns)
    payment_comparison(rows, columns)


if __name__ == "__main__":
    main()
