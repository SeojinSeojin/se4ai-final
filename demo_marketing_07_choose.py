"""Rank customers for two campaigns using a small sample of past responses."""

import csv
import math
import random
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
TRAIN_BUDGET = 128
CHECK_BUDGET = 80
SHORTLIST_SIZE = 10
FEATURES = (
    "INCOME", "KIDHOME", "TEENHOME", "RECENCY", "MNTWINES",
    "MNTFRUITS", "MNTMEATPRODUCTS", "MNTFISHPRODUCTS", "MNTSWEETPRODUCTS",
    "MNTGOLDPRODS", "NUMDEALSPURCHASES+", "NUMWEBPURCHASES+",
    "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+", "NUMWEBVISITSMONTH+",
    "ACCEPTEDCMPOVERALL", "COMPLAIN-", "AGE", "CUSTOMER_DAYS+",
)


def number(value):
    return None if value in {"?", ""} else float(value)


def read_customers():
    customers = []
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        for row in reader:
            # This file has no customer ID. Use the source CSV line number.
            features = tuple(number(row[name]) for name in FEATURES)
            customers.append((reader.line_num, features, row[RESPONSE]))
    return customers


def prepare_features(customers):
    # Process predictor values without consulting any outcomes. Log scaling
    # limits the effect of unusually high spending and purchase counts.
    values = [
        [None if value is None else math.copysign(math.log1p(abs(value)), value)
         for value in features]
        for _, features, _ in customers
    ]
    centers = []
    scales = []
    for column in zip(*values):
        observed = [value for value in column if value is not None]
        center = sum(observed) / len(observed) if observed else 0.0
        variance = sum((value - center) ** 2 for value in observed)
        centers.append(center)
        scales.append(math.sqrt(variance / len(observed)) if variance else 1.0)
    return [
        [1.0] + [
            0.0 if value is None else max(-4.0, min(4.0, (value - center) / scale))
            for value, center, scale in zip(row, centers, scales)
        ]
        for row in values
    ]


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def fit(samples, width):
    """Fit a logistic ranking model with L2 regularization."""
    weights = [0.0] * width
    if not samples:
        return weights
    for _ in range(250):
        gradient = [0.0] * width
        for features, outcome in samples:
            score = max(-35.0, min(35.0, dot(weights, features)))
            error = 1.0 / (1.0 + math.exp(-score)) - outcome
            for index, value in enumerate(features):
                gradient[index] += error * value
        for index in range(width):
            penalty = 0.1 * weights[index] if index else 0.0
            weights[index] -= 0.25 * (gradient[index] / len(samples) + penalty)
    return weights


def has_children(features):
    # Both younger children and teenagers count. Unknown counts alone do not
    # establish that a household qualifies.
    return any(value is not None and value > 0 for value in features[1:3])


def print_check(label, indices, outcomes, scores):
    if not indices:
        print(f"{label}: no usable past responses in the check sample.")
        return
    ranked = sorted(indices, key=lambda index: -scores[index])
    top = ranked[:math.ceil(len(ranked) / 4)]
    print(
        f"{label}: {sum(outcomes[i] for i in top)}/{len(top)} responded among "
        f"the highest-scored quarter, versus "
        f"{sum(outcomes[i] for i in ranked)}/{len(ranked)} across the check sample."
    )


def print_shortlist(title, candidates, customers, scores):
    ranked = sorted(candidates, key=lambda index: (-scores[index], customers[index][0]))
    shortlist = ranked[:SHORTLIST_SIZE]
    print(f"\n{title}")
    print(f"Showing {len(shortlist)} of {len(ranked):,} eligible customers, best first.")
    print("Rank  CSV line  Children  Teens")
    for rank, index in enumerate(shortlist, start=1):
        line, features, _ = customers[index]
        children, teens = ("?" if val is None else f"{val:g}" for val in features[1:3])
        print(f"{rank:>4}  {line:>8}  {children:>8}  {teens:>5}")


def main():
    customers = read_customers()
    features = prepare_features(customers)
    order = list(range(len(customers)))
    random.Random(42).shuffle(order)
    training = order[:TRAIN_BUDGET]
    check = order[TRAIN_BUDGET:TRAIN_BUDGET + CHECK_BUDGET]
    outcomes = {}
    for index in training + check:
        value = number(customers[index][2])
        if value in (0, 1):
            outcomes[index] = int(value)

    samples = [(features[index], outcomes[index]) for index in training if index in outcomes]
    weights = fit(samples, len(FEATURES) + 1)
    scores = [dot(weights, row) for row in features]
    checked = [index for index in check if index in outcomes]
    candidates = order[TRAIN_BUDGET + CHECK_BUDGET:]
    family = [index for index in candidates if has_children(customers[index][1])]

    print("Who should Sam contact first?")
    lookups = len(training) + len(check)
    print(f"Past responses looked up: {lookups:,} of {len(customers):,} "
          f"({lookups / len(customers):.1%}).")
    print(f"The model learned from {len(samples)} usable responses. "
          f"Another {len(checked)} were reserved to check the ranking.")
    print_check("All customers", checked, outcomes, scores)
    print_check("Households with children",
                [i for i in checked if has_children(customers[i][1])], outcomes, scores)
    print("The check uses past campaigns. These counts are a guide for prioritizing contact.")

    print_shortlist("1. General campaign", candidates, customers, scores)
    print_shortlist("2. Family campaign (children or teens at home)", family, customers, scores)
    print("\nCSV line numbers refer to Marketing_Analytics.csv, counting the header as line 1.")


if __name__ == "__main__":
    main()
