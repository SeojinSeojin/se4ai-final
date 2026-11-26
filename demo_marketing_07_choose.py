"""Rank customers for outreach using a small sample of past campaign responses."""

import csv
import math
import random
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
LOOKUP_BUDGET = 64
SHORTLIST_SIZE = 10

# Use information available before the campaign. Several purchase counts and
# customer tenure have MOOT goal markers but are known customer history here.
FEATURES = (
    "KIDHOME", "TEENHOME", "RECENCY", "MNTWINES", "MNTTOTAL",
    "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+",
    "NUMWEBVISITSMONTH+", "ACCEPTEDCMPOVERALL", "CUSTOMER_DAYS+",
)


def numeric(value):
    return None if value == "?" else float(value)


def family(row):
    return any((numeric(row[name]) or 0) > 0 for name in ("KIDHOME", "TEENHOME"))


def predictors(rows):
    """Fill missing inputs with the median and scale each numeric column."""
    columns = []
    for name in FEATURES:
        values = [numeric(row[name]) for row in rows]
        known = [value for value in values if value is not None]
        center = median(known) if known else 0.0
        filled = [center if value is None else value for value in values]
        scale = math.sqrt(sum((value - center) ** 2 for value in filled) / len(rows))
        columns.append([
            max(-4.0, min(4.0, (value - center) / (scale or 1.0)))
            for value in filled
        ])
    return list(zip(*columns))


def look_up_responses(rows):
    """Divide the lookup budget between households with and without kids."""
    rng = random.Random(7)
    families = [index for index, row in enumerate(rows) if family(row)]
    others = [index for index, row in enumerate(rows) if not family(row)]
    family_count = min(len(families), LOOKUP_BUDGET // 2)
    other_count = min(len(others), LOOKUP_BUDGET - family_count)
    family_count = min(len(families), LOOKUP_BUDGET - other_count)
    selected = rng.sample(families, family_count) + rng.sample(others, other_count)

    responses = {}
    for index in selected:
        responses[index] = numeric(rows[index][RESPONSE])
    return responses


def fit_logistic(examples, width):
    """Fit a regularized logistic model by batch gradient descent."""
    weights = [0.0] * width
    bias = 0.0
    for _ in range(400):
        gradient = [0.0] * width
        bias_gradient = 0.0
        for inputs, response in examples:
            score = bias + sum(weight * value for weight, value in zip(weights, inputs))
            error = 1.0 / (1.0 + math.exp(-score)) - response
            bias_gradient += error
            for index, value in enumerate(inputs):
                gradient[index] += error * value
        bias -= 0.1 * bias_gradient / len(examples)
        for index, change in enumerate(gradient):
            weights[index] -= 0.1 * (change / len(examples) + 0.1 * weights[index])
    return weights


def print_shortlist(title, indices):
    print(f"\n{title}")
    for rank, index in enumerate(indices[:SHORTLIST_SIZE], start=1):
        print(f"  {rank:2}. CSV record {index + 2}")


def main():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    inputs = predictors(rows)
    responses = look_up_responses(rows)
    examples = [
        (inputs[index], response)
        for index, response in responses.items()
        if response is not None
    ]
    print(f"Looked up {len(responses)} past responses across {len(rows):,} customers.")
    print(f"Of those, {sum(response == 1 for _, response in examples)} said yes "
          f"and {sum(response == 0 for _, response in examples)} said no.")
    if len({response for _, response in examples}) < 2:
        print("The sample needs both yes and no responses to rank customers.")
        return

    weights = fit_logistic(examples, len(FEATURES))
    scores = [sum(weight * value for weight, value in zip(weights, row)) for row in inputs]
    ranked = sorted(
        (index for index in range(len(rows)) if index not in responses),
        key=lambda index: (-scores[index], index),
    )
    print("Start at the top of the relevant list and work down as budget allows.")
    print("The ranking is an estimate based on the small sample.")
    print("CSV record numbers start at 1 for the header. The file has no customer ID.")

    print_shortlist("General campaign — customers most likely to respond", ranked)
    print_shortlist(
        "Family campaign — customers most likely to respond with a child or teen at home",
        [index for index in ranked if family(rows[index])],
    )


if __name__ == "__main__":
    main()
