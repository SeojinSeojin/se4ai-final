"""Compare three ways to spend the same customer contact budget."""

import csv
import math
import random
from bisect import bisect_left, bisect_right
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
FOLDS = 5
CONTACT_FRACTION = 0.10
# Use information available before the campaign being evaluated.
FEATURES = (
    ("INCOME", True),
    ("RECENCY", False),
    ("MNTTOTAL", True),
    ("MNTWINES", True),
    ("MNTMEATPRODUCTS", True),
    ("ACCEPTEDCMPOVERALL", False),
    ("ACCEPTEDCMP1", False),
    ("ACCEPTEDCMP2", False),
    ("ACCEPTEDCMP3", False),
    ("ACCEPTEDCMP4", False),
    ("ACCEPTEDCMP5", False),
    ("NUMWEBPURCHASES+", False),
    ("NUMCATALOGPURCHASES+", False),
    ("NUMSTOREPURCHASES+", False),
    ("NUMDEALSPURCHASES+", False),
    ("NUMWEBVISITSMONTH+", False),
    ("CUSTOMER_DAYS+", False),
    ("KIDHOME", False),
    ("TEENHOME", False),
    ("AGE", False),
)


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = [name for name in reader.fieldnames if not name.endswith("X")]
        customers = []
        for row in reader:
            if row[RESPONSE] == "?":
                continue
            customer = {}
            for name in columns:
                value = row[name]
                if value == "?":
                    customer[name] = None
                elif name[0].isupper():
                    customer[name] = float(value)
                else:
                    customer[name] = value
            customers.append(customer)
    return customers


def make_folds(customers):
    rng = random.Random(42)
    folds = [[] for _ in range(FOLDS)]
    for outcome in (0, 1):
        group = [row for row in customers if row[RESPONSE] == outcome]
        rng.shuffle(group)
        for index, row in enumerate(group):
            folds[index % FOLDS].append(row)
    for fold in folds:
        rng.shuffle(fold)
    return folds


def transform(value, use_log):
    if value is None:
        return None
    return math.log1p(max(0, value)) if use_log else value


def fit_scaling(training):
    scaling = []
    for name, use_log in FEATURES:
        observed = [
            transform(row[name], use_log) for row in training if row[name] is not None
        ]
        center = median(observed) if observed else 0.0
        spread = (
            math.sqrt(sum((value - center) ** 2 for value in observed) / len(observed))
            if observed else 0.0
        )
        scaling.append((center, spread or 1.0))
    return scaling


def feature_vector(row, scaling):
    vector = [1.0]
    for (name, use_log), (center, spread) in zip(FEATURES, scaling):
        value = transform(row[name], use_log)
        standardized = 0.0 if value is None else (value - center) / spread
        vector.append(max(-5.0, min(5.0, standardized)))
    return vector


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def fit_response_model(training, scaling):
    """Fit L2-regularized logistic regression with batch gradient descent."""
    examples = [(feature_vector(row, scaling), row[RESPONSE]) for row in training]
    weights = [0.0] * (len(FEATURES) + 1)
    for _ in range(250):
        gradients = [0.0] * len(weights)
        for vector, outcome in examples:
            score = dot(weights, vector)
            probability = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, score))))
            error = probability - outcome
            for index, value in enumerate(vector):
                gradients[index] += error * value
        for index, gradient in enumerate(gradients):
            penalty = 0.02 * weights[index] if index else 0.0
            weights[index] -= 0.25 * (gradient / len(examples) + penalty)
    return weights


def percentile(reference, value):
    if value is None or not reference:
        return 0.5
    first = bisect_left(reference, value)
    last = bisect_right(reference, value)
    return (first + last) / (2 * len(reference))


def evaluate(customers):
    folds = make_folds(customers)
    hits = [0, 0, 0]
    contacts = 0
    for index, held_out in enumerate(folds):
        training = [row for i, fold in enumerate(folds) if i != index for row in fold]
        scaling = fit_scaling(training)
        weights = fit_response_model(training, scaling)
        baseline_columns = ("MNTTOTAL", "ACCEPTEDCMPOVERALL")
        references = {
            name: sorted(row[name] for row in training if row[name] is not None)
            for name in ("INCOME", *baseline_columns)
        }

        def history_score(row):
            return sum(percentile(references[name], row[name]) for name in baseline_columns)

        strategies = (
            lambda row: percentile(references["INCOME"], row["INCOME"]),
            history_score,
            lambda row: dot(weights, feature_vector(row, scaling)),
        )
        quota = round(len(held_out) * CONTACT_FRACTION)
        contacts += quota
        for i, score in enumerate(strategies):
            selected = sorted(held_out, key=score, reverse=True)[:quota]
            hits[i] += sum(row[RESPONSE] == 1 for row in selected)
    return contacts, hits


def compare(question, baseline, baseline_hits, model_hits, contacts):
    difference = model_hits - baseline_hits
    print(f"\n{question}")
    if difference > 0:
        print(f"Yes. The response model found {difference} more responders.")
    elif difference < 0:
        print(f"No. The response model found {-difference} fewer responders.")
    else:
        print("They tied in this test.")
    print(
        f"  Response model  {model_hits} of {contacts} responded "
        f"({model_hits / contacts:.1%})."
    )
    print(
        f"  {baseline}  {baseline_hits} of {contacts} responded "
        f"({baseline_hits / contacts:.1%})."
    )


def main():
    customers = load_customers()
    contacts, (richest, history, model) = evaluate(customers)
    print("Who should get Sam's next campaign?")
    print(
        f"We tested all three methods on {len(customers):,} customers. Each method "
        f"got {contacts} contacts, about 10% of the list."
    )
    print(
        "We split the list into five groups and trained the model on the other four "
        "before ranking each group. We counted actual campaign yeses."
    )
    compare("1. Can we do better than contacting the richest customers?",
            "Highest income", richest, model, contacts)
    compare("2. Can we beat targeting high spenders who said yes most often?",
            "Spending and past yeses", history, model, contacts)
    print(
        "\nWe gave historical spending and past campaign yeses equal weight after "
        "converting each to a percentile rank."
    )
    print(
        "The data measures campaign response. Future purchases, retention and the "
        "extra sales caused by contacting someone would need a separate test."
    )


if __name__ == "__main__":
    main()
