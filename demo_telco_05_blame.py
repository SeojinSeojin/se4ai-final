"""Profile fiber churn and estimate the adjusted association with payment method."""

from collections import Counter
from math import erfc, exp, log1p, pi, sqrt
from pathlib import Path
from statistics import median

import ezr
from demo_telco_01_remember import readable
from demo_telco_03_remember import churn_summary


def sigmoid(score):
    tail = exp(-abs(score))
    return 1 / (1 + tail) if score >= 0 else tail / (1 + tail)


def fit_logistic(outcomes, columns):
    """Fit an additive logistic model by updating one coefficient at a time."""
    scores = [0.0] * len(outcomes)
    probabilities = [0.5] * len(outcomes)
    coefficients = [0.0] * len(columns)
    previous_loss = float("inf")
    for _ in range(2000):
        for j, column in enumerate(columns):
            gradient = curvature = 0.0
            for i, value in column:
                p = probabilities[i]
                gradient += value * (outcomes[i] - p)
                curvature += value * value * p * (1 - p)
            if not curvature:
                continue
            step = max(-1, min(1, gradient / curvature))
            coefficients[j] += step
            for i, value in column:
                scores[i] += step * value
                probabilities[i] = sigmoid(scores[i])
        loss = sum(max(score, 0) - outcome * score + log1p(exp(-abs(score)))
                   for outcome, score in zip(outcomes, scores))
        if abs(previous_loss - loss) < 0.001:
            return coefficients, scores, loss
        previous_loss = loss
    raise RuntimeError("The churn model did not converge")


def feature_columns(rows, field):
    values = [row[field] for row in rows]
    if field[0].isupper():
        summary = ezr.adds(values, ezr.Col(field))
        if not summary.sd:
            return []
        return [[(i, (value - summary.mu) / summary.sd)
                 for i, value in enumerate(values)]]
    # Pool signup-month records with month one to avoid a group with no churn.
    if field == "tenure":
        values = [max(1, value) for value in values]
    groups = {}
    for i, value in enumerate(values):
        groups.setdefault(value, []).append((i, 1))
    reference = (min(groups) if field == "paymentMethod"
                 else max(groups, key=lambda level: len(groups[level])))
    return [groups[level] for level in sorted(groups) if level != reference]


def payment_report(customers, controls):
    payment = "paymentMethod"
    rows = [row for row in customers
            if all(row[field] not in ("?", "") for field in (*controls, payment))]
    outcomes = [row["churn"] == "Yes" for row in rows]
    columns = [[(i, 1) for i in range(len(rows))]]
    for field in controls:
        columns.extend(feature_columns(rows, field))
    payment_columns = feature_columns(rows, payment)
    _, _, baseline_loss = fit_logistic(outcomes, columns)
    coefficients, scores, full_loss = fit_logistic(outcomes, columns + payment_columns)

    methods = sorted({row[payment] for row in rows})
    offsets = dict(zip(methods, [0.0, *coefficients[len(columns):]]))
    base_scores = [score - offsets[row[payment]] for score, row in zip(scores, rows)]
    rates = {method: sum(sigmoid(score + offset) for score in base_scores) / len(rows)
             for method, offset in offsets.items()}
    # Four methods add three coefficients. This is the chi-square(3) upper tail.
    statistic = max(0, 2 * (baseline_loss - full_loss))
    p_value = erfc(sqrt(statistic / 2)) + sqrt(2 * statistic / pi) * exp(-statistic / 2)
    highest = max(rates, key=rates.get)
    lowest = min(rates, key=rates.get)

    print("\nDoes payment method matter after accounting for other customer details?")
    conclusion = ("Payment method was associated with churn after adjustment."
                  if p_value < 0.05 else
                  "The adjusted comparison did not show a clear link between payment and churn.")
    print(f"{conclusion} (overall p = {p_value:.2g})")
    print(f"Estimated churn rates for the same mix of {len(rows):,} customers "
          "with complete records, using each payment method in turn")
    for method, rate in sorted(rates.items(), key=lambda item: -item[1]):
        print(f"  {readable(method)} — {rate:.1%}")
    print(f"The estimated gap between {readable(highest).lower()} and "
          f"{readable(lowest).lower()} was {100 * (rates[highest] - rates[lowest]):.1f} "
          "percentage points.")
    print("The model accounts for recorded demographics, household, services, contract, "
          "tenure, paperless billing and charges. It groups zero and one month of tenure. "
          "A payment switch would need a trial "
          "to establish whether it reduces churn.")


def fiber_report(customers):
    fiber = [row for row in customers if row["internetService"] == "Fiber_optic"]
    counts = Counter(row["churn"] for row in fiber)
    left, stayed = ([row for row in fiber if row["churn"] == outcome]
                    for outcome in ("Yes", "No"))
    print("What do fiber customers who left have in common?")
    print(f"Among fiber customers, {churn_summary(counts)}.")
    print("Comparisons show customers who left first, followed by those who stayed.")
    for field, value, label in (
        ("contract", "Month_to_month", "Month-to-month contract"),
        ("onlineSecurity", "No", "No online security"),
        ("techSupport", "No", "No tech support"),
        ("paymentMethod", "Electronic_check", "Paid by electronic check"),
    ):
        summaries = [ezr.adds((row[field] for row in group), ezr.Sym())
                     for group in (left, stayed)]
        shares = [summary.has.get(value, 0) / summary.n for summary in summaries]
        print(f"  {label} — {shares[0]:.1%} vs. {shares[1]:.1%}")
    months = [median(row["tenure"] for row in group if row["tenure"] != "?")
              for group in (left, stayed)]
    print(f"  Median time as a customer — {months[0]:g} vs. {months[1]:g} months")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    names = next(source)
    customers = [dict(zip(names, row)) for row in source]
    customers = [row for row in customers if row["churn"] in ("Yes", "No")]
    controls = [name for name in names if not name.endswith("X")
                and name not in {"customerID", "churn", "paymentMethod"}]
    fiber_report(customers)
    payment_report(customers, controls)


if __name__ == "__main__":
    main()
