"""Describe fiber churn and estimate the adjusted payment-method association."""

from collections import defaultdict
from math import exp
from pathlib import Path
from statistics import median, quantiles

import ezr


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
PAYMENT = {
    "Electronic_check": "Electronic check",
    "Mailed_check": "Mailed check",
    "Bank_transfer_(automatic)": "Automatic bank transfer",
    "Credit_card_(automatic)": "Automatic credit card",
}


def describe_fiber(table):
    index = table.names.index
    fiber = [row for row in table.rows if row[index("internetService")] == "Fiber_optic"]
    left = [row for row in fiber if row[index("churn")] == "Yes"]
    stayed = [row for row in fiber if row[index("churn")] == "No"]

    print("What do fiber customers who leave have in common?")
    print(f"  {len(left):,} of {len(fiber):,} fiber customers left ({len(left) / len(fiber):.1%}).")
    print("                                          Left    Stayed")
    for name, value, label in [
        ("contract", "Month_to_month", "Month-to-month contract"),
        ("onlineSecurity", "No", "No online security"),
        ("techSupport", "No", "No tech support"),
        ("paperlessBilling", "Yes", "Paperless billing"),
        ("paymentMethod", "Electronic_check", "Paid by electronic check"),
    ]:
        at = index(name)
        rates = [
            sum(row[at] == value for row in group)
            / sum(row[at] not in ("?", "") for row in group)
            for group in (left, stayed)
        ]
        print(f"  {label:38} {rates[0]:6.1%}   {rates[1]:6.1%}")
    at = index("tenure")
    months = [median(float(row[at]) for row in group if row[at] not in ("?", ""))
              for group in (left, stayed)]
    print(f"  Median time as a customer was {months[0]:g} months for those who left")
    print(f"  and {months[1]:g} months for those who stayed.")
    print("  These patterns overlap and describe where churn was concentrated.")


def predictors(columns, rows):
    """Build sparse model columns, retaining numeric goals as adjustment variables."""
    for col in columns:
        values = [row[col.at] for row in rows]
        if isinstance(col, ezr.Num):
            low, high = min(values), max(values)
            if low == high:
                continue
            scaled = [(value - low) / (high - low) for value in values]
            yield list(enumerate(scaled))
            for knot in sorted(set(quantiles(scaled, n=4)) - {0, 1}):
                yield [(i, (value - knot) / (1 - knot))
                       for i, value in enumerate(scaled) if value > knot]
        else:
            groups = defaultdict(list)
            for i, value in enumerate(values):
                groups[value].append((i, 1))
            reference = max(groups, key=lambda value: len(groups[value]))
            yield from (entries for value, entries in groups.items() if value != reference)


def probability(score):
    return 1 / (1 + exp(-score))


def fit_logistic(features, outcome):
    """Fit ridge logistic regression with cyclic coordinate updates."""
    weights = [0.0] * len(features)
    scores = [0.0] * len(outcome)
    fitted = [0.5] * len(outcome)
    for _ in range(2000):
        largest_step = 0
        for j, entries in enumerate(features):
            penalty = 1 if j else 0
            gradient = -penalty * weights[j]
            curvature = float(penalty)
            for i, value in entries:
                p = fitted[i]
                gradient += value * (outcome[i] - p)
                curvature += value * value * p * (1 - p)
            step = max(-1, min(1, gradient / curvature))
            weights[j] += step
            for i, value in entries:
                scores[i] += step * value
                fitted[i] = probability(scores[i])
            largest_step = max(largest_step, abs(step))
        if largest_step < 0.0005:
            return weights, scores
    raise RuntimeError("The payment model did not converge")


def compare_payment(table):
    outcome_at = table.names.index("churn")
    payment_at = table.names.index("paymentMethod")
    controls = [col for at, col in table.cols.items()
                if at not in (outcome_at, payment_at) and col.txt != "customerID"]
    required = [col.at for col in controls] + [outcome_at, payment_at]
    rows = [row for row in table.rows if all(row[at] not in ("?", "") for at in required)]
    outcome = [row[outcome_at] == "Yes" for row in rows]

    features = [[(i, 1) for i in range(len(rows))]]
    features.extend(predictors(controls, rows))
    methods = list(PAYMENT)
    groups = {method: [] for method in methods}
    for i, row in enumerate(rows):
        groups[row[payment_at]].append(i)
    features.extend([(i, 1) for i in groups[method]] for method in methods)

    weights, scores = fit_logistic(features, outcome)
    payment_weights = dict(zip(methods, weights[-len(methods):]))
    baseline = [score - payment_weights[row[payment_at]] for score, row in zip(scores, rows)]
    adjusted = {
        method: sum(probability(score + weight) for score in baseline) / len(rows)
        for method, weight in payment_weights.items()
    }

    print("\nDoes payment method matter after accounting for other customer differences?")
    highest = max(adjusted, key=adjusted.get)
    print(f"  {PAYMENT[highest]} has the highest estimated churn after adjustment.")
    print("  Payment method                 Customers   Observed   Adjusted")
    for method in methods:
        group = groups[method]
        observed = sum(outcome[i] for i in group) / len(group)
        print(f"  {PAYMENT[method]:28} {len(group):9,}   {observed:8.1%}   {adjusted[method]:8.1%}")
    gap = adjusted["Electronic_check"] - adjusted["Bank_transfer_(automatic)"]
    print(f"  The adjusted gap between electronic check and automatic bank transfer is")
    print(f"  {gap * 100:.1f} percentage points.")
    print(f"  The model compares payment methods across the same {len(rows):,} customer")
    print("  profiles, holding all recorded customer characteristics fixed, including")
    print("  tenure, contract, services, and charges. Customer IDs are excluded.")
    print("  This is an association. The data cannot tell us whether switching")
    print("  payment methods would keep customers from leaving.")


def main():
    rows = ezr.csv(str(DATA))
    header = next(rows)
    # ezr expects '?' for missing cells, including in its numeric summaries.
    table = ezr.Tbl(iter_rows(header, rows))
    describe_fiber(table)
    compare_payment(table)


def iter_rows(header, rows):
    yield header
    for row in rows:
        yield ["?" if value == "" else value for value in row]


if __name__ == "__main__":
    main()
