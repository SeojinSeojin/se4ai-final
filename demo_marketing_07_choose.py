"""Rank contacts using a small, reproducible sample of past campaign responses."""

import csv
import math
from pathlib import Path
import random
from statistics import mean, pstdev


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE_COLUMN = "RESPONSE+"
RESPONSE_BUDGET = 160
VALIDATION_SIZE = 40
SHORTLIST_SIZE = 20

# Use past campaign history, shopping activity, and household information.
# Use one campaign-history total and individual product categories to avoid
# representing the same information twice.
FEATURES = {
    "KIDHOME", "TEENHOME", "RECENCY", "MNTWINES", "MNTFRUITS",
    "MNTMEATPRODUCTS", "MNTFISHPRODUCTS", "MNTSWEETPRODUCTS",
    "MNTGOLDPRODS", "NUMDEALSPURCHASES", "NUMWEBPURCHASES",
    "NUMCATALOGPURCHASES", "NUMSTOREPURCHASES", "NUMWEBVISITSMONTH",
    "ACCEPTEDCMPOVERALL", "CUSTOMER_DAYS",
}


def number(value):
    return None if value == "?" else float(value)


def feature_matrix(customers, columns):
    standardized = []
    for column in columns:
        values = [number(customer[column]) for customer in customers]
        known = [value for value in values if value is not None]
        center = mean(known) if known else 0.0
        scale = (pstdev(known) if known else 0.0) or 1.0
        # Missing predictor values take the column mean.
        standardized.append([
            (value - center) / scale if value is not None else 0.0
            for value in values
        ])
    return [(1.0, *values) for values in zip(*standardized)]


def score(features, weights):
    return sum(value * weight for value, weight in zip(features, weights))


def fit(matrix, examples):
    """Fit L2-regularized logistic regression with batch gradient descent."""
    weights = [0.0] * len(matrix[0])
    for _ in range(400):
        gradient = [0.0] * len(weights)
        for index, response in examples:
            features = matrix[index]
            log_odds = max(-35.0, min(35.0, score(features, weights)))
            error = 1.0 / (1.0 + math.exp(-log_odds)) - response
            for j, value in enumerate(features):
                gradient[j] += error * value
        for j, change in enumerate(gradient):
            penalty = 0.08 * weights[j] if j else 0.0
            weights[j] -= 0.2 * (change / len(examples) + penalty)
    return weights


def has_children(customer):
    return any((number(customer[column]) or 0) > 0
               for column in ("KIDHOME", "TEENHOME"))


def print_shortlist(title, ranked, eligible):
    print(f"\n{title}")
    print(f"Showing up to {SHORTLIST_SIZE} customers, highest estimated response likelihood first.")
    selected = [index + 2 for index in ranked if eligible(index)][:SHORTLIST_SIZE]
    print("CSV lines to contact: " + (", ".join(map(str, selected)) or "none"))


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = [
            name for name in reader.fieldnames
            if name[0].isupper() and not name.endswith("X")
            and name.rstrip("+-") in FEATURES
        ]
        customers = list(reader)

    matrix = feature_matrix(customers, columns)
    sample = random.Random(42).sample(
        range(len(customers)), min(RESPONSE_BUDGET, len(customers))
    )
    # Only inspect the response field for sampled customers, even if it is missing.
    examples = []
    for index in sample:
        response = number(customers[index][RESPONSE_COLUMN])
        if response in (0, 1):
            examples.append((index, response))

    validation_size = min(VALIDATION_SIZE, len(examples) // 4)
    print(f"Looked up {len(sample):,} of {len(customers):,} past responses "
          f"({len(sample) / len(customers):.1%}).")
    if validation_size:
        validation = examples[:validation_size]
        trial_weights = fit(matrix, examples[validation_size:])
        ordered = sorted(validation, key=lambda item: score(matrix[item[0]], trial_weights),
                         reverse=True)
        top = ordered[:max(1, len(ordered) // 4)]
        print(f"In a small test set, {sum(response == 1 for _, response in top)} "
              f"of the top {len(top)} responded, compared with "
              f"{sum(response == 1 for _, response in validation)} "
              f"of all {len(validation)} test customers.")

    weights = fit(matrix, examples)
    looked_up = set(sample)
    ranked = sorted(
        (index for index in range(len(customers)) if index not in looked_up),
        key=lambda index: score(matrix[index], weights),
        reverse=True,
    )
    print("The lists contain customers whose past response was not looked up. "
          "The CSV header is line 1.")
    print_shortlist("1. General campaign", ranked, lambda index: True)
    print_shortlist("2. Family campaign (children or teens at home)", ranked,
                    lambda index: has_children(customers[index]))
    print("\nFamily rankings use the general campaign response model because "
          "the file has no family campaign results.")


if __name__ == "__main__":
    main()
