"""Rank customers using a small, shared sample of past campaign responses."""

import csv
import math
import random
from pathlib import Path
from statistics import mean, pstdev

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
LABEL_BUDGET = 120
SHORTLIST_SIZE = 10
# Use activity known before the campaign and omit redundant spending totals.
PREDICTORS = (
    "KIDHOME", "TEENHOME", "RECENCY", "MNTTOTAL",
    "NUMDEALSPURCHASES+", "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+",
    "NUMSTOREPURCHASES+", "NUMWEBVISITSMONTH+", "ACCEPTEDCMPOVERALL",
)


def number(value):
    value = value.strip()
    return None if value in ("", "?") else float(value)


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        required = set(PREDICTORS) | {RESPONSE}
        numeric = {
            name for name in reader.fieldnames or ()
            if name[:1].isupper() and not name.endswith("X")
        }
        if missing := required - numeric:
            raise ValueError(f"Missing numeric columns: {', '.join(sorted(missing))}")
        return list(reader)


def customer_features(customers):
    columns = []
    for name in PREDICTORS:
        values = [number(customer[name]) for customer in customers]
        known = [value for value in values if value is not None]
        center = mean(known) if known else 0
        spread = (pstdev(known) if known else 0) or 1
        columns.append([
            0.0 if value is None else (value - center) / spread
            for value in values
        ])
    return [(1.0, *values) for values in zip(*columns)]


def sample_responses(customers, features):
    sample = []
    looked_up = 0
    rng = random.Random(42)
    for index in rng.sample(range(len(customers)), min(LABEL_BUDGET, len(customers))):
        looked_up += 1
        response = number(customers[index][RESPONSE])
        if response is not None:
            if response not in (0, 1):
                raise ValueError("Past campaign responses must be 0 or 1.")
            sample.append((features[index], response))
    return sample, looked_up


def fit_response_model(sample):
    """Fit logistic regression with L2 regularization on the slopes."""
    weights = [0.0] * (len(PREDICTORS) + 1)
    for _ in range(250):
        gradient = [0.0] * len(weights)
        for features, response in sample:
            score = sum(weight * value for weight, value in zip(weights, features))
            probability = 1 / (1 + math.exp(-max(-60, min(60, score))))
            for index, value in enumerate(features):
                gradient[index] += (probability - response) * value
        for index, weight in enumerate(weights):
            penalty = 0.05 * weight if index else 0.0
            weights[index] -= 0.2 * (gradient[index] / len(sample) + penalty)
    return weights


def has_children(customer):
    return any((number(customer[name]) or 0) > 0 for name in ("KIDHOME", "TEENHOME"))


def print_shortlist(title, ranked, eligible_count):
    print(f"\n{title} ({eligible_count:,} eligible)")
    if not ranked:
        print("  No eligible customers.")
        return
    print("  Contact in this order, up to your budget:")
    for rank, index in enumerate(ranked[:SHORTLIST_SIZE], start=1):
        print(f"  {rank:>2}. CSV row {index + 2:,}")


def main():
    customers = load_customers()
    features = customer_features(customers)
    sample, looked_up = sample_responses(customers, features)
    positives = int(sum(response for _, response in sample))
    family_count = sum(has_children(customer) for customer in customers)

    print("Campaign contact shortlists")
    print(f"Looked up {looked_up:,} of {len(customers):,} past responses for both lists.")
    print(f"Of the {len(sample):,} known responses in that sample, {positives:,} said yes.")
    if not 0 < positives < len(sample):
        print("Both campaigns need at least one past yes and one past no to rank customers.")
        return

    weights = fit_response_model(sample)
    # Log-odds and probabilities give the same ranking.
    ranked = sorted(
        range(len(customers)),
        key=lambda index: -sum(
            weight * value for weight, value in zip(weights, features[index])
        ),
    )
    family_ranked = [index for index in ranked if has_children(customers[index])]

    print("The file has no customer ID. Row numbers count the header as row 1.")
    print("The rankings estimate who is more likely to say yes to an offer.")
    print_shortlist("General campaign", ranked, len(customers))
    print_shortlist("Family campaign (children or teens at home)", family_ranked, family_count)


if __name__ == "__main__":
    main()
