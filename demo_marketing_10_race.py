"""Compare three ways to fill the same grocery campaign contact list."""

import csv
import math
import random
from pathlib import Path
from statistics import mean, median, pstdev


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
INCOME = "INCOME"
SPEND = "MNTTOTAL"
ACCEPTS = "ACCEPTEDCMPOVERALL"
CONTACT_FRACTION = 0.10
FOLDS = 5
# Use shopping and past campaign history. The campaign response is the label.
FEATURES = (
    INCOME, "RECENCY", SPEND, ACCEPTS, "MNTWINES", "MNTMEATPRODUCTS",
    "NUMDEALSPURCHASES+", "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+",
    "NUMSTOREPURCHASES+", "NUMWEBVISITSMONTH+", "CUSTOMER_DAYS+",
    "COMPLAIN-", "KIDHOME", "TEENHOME",
    "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3", "ACCEPTEDCMP4",
    "ACCEPTEDCMP5",
)


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        table = csv.reader(source)
        columns = next(table)
        records = set()
        customers = []
        for cells in table:
            row = {
                name: (None if value == "?" else
                       float(value) if name[0].isupper() else value)
                for name, value in zip(columns, cells, strict=True)
                if not name.endswith("X")
            }
            record = tuple(row.values())
            if row[RESPONSE] in (0, 1) and record not in records:
                customers.append(row)
                records.add(record)
    return customers


def split_folds(customers):
    rng = random.Random(42)
    folds = [[] for _ in range(FOLDS)]
    for label in (0, 1):
        group = [row for row in customers if row[RESPONSE] == label]
        rng.shuffle(group)
        for index, row in enumerate(group):
            folds[index % FOLDS].append(row)
    for fold in folds:
        rng.shuffle(fold)
    return folds


def sigmoid(score):
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, score))))


def fit_ranker(training):
    centers = []
    scales = []
    for name in FEATURES:
        values = [row[name] for row in training if row[name] is not None]
        centers.append(median(values) if values else 0.0)
        scales.append((pstdev(values) or 1.0) if values else 1.0)

    def encode(row):
        return [1.0] + [
            0.0 if row[name] is None else (row[name] - center) / scale
            for name, center, scale in zip(FEATURES, centers, scales)
        ]

    examples = [(encode(row), row[RESPONSE]) for row in training]
    weights = [0.0] * (len(FEATURES) + 1)
    for _ in range(220):
        gradient = [0.0] * len(weights)
        for features, response in examples:
            error = sigmoid(sum(w * x for w, x in zip(weights, features))) - response
            for index, value in enumerate(features):
                gradient[index] += error * value
        for index, weight in enumerate(weights):
            penalty = 0.02 * weight if index else 0.0
            weights[index] -= 0.3 * (gradient[index] / len(examples) + penalty)

    return lambda row: sum(w * x for w, x in zip(weights, encode(row)))


def value_or_bottom(value):
    return -math.inf if value is None else value


def ranks(customers, column):
    """Return ascending ranks with ties receiving the same average rank."""
    values = [value_or_bottom(row[column]) for row in customers]
    ordered = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and values[ordered[end]] == values[ordered[start]]:
            end += 1
        for position in range(start, end):
            result[ordered[position]] = (start + end - 1) / 2
        start = end
    return result


def race(folds):
    responders = [0, 0, 0]
    contacts = 0
    for index, held_out in enumerate(folds):
        training = [row for i, fold in enumerate(folds) if i != index for row in fold]
        predict = fit_ranker(training)
        budget = round(CONTACT_FRACTION * len(held_out))
        contacts += budget
        scores = (
            [value_or_bottom(row[INCOME]) for row in held_out],
            [spend + accepts for spend, accepts in
             zip(ranks(held_out, SPEND), ranks(held_out, ACCEPTS))],
            [predict(row) for row in held_out],
        )
        for method, method_scores in enumerate(scores):
            order = sorted(range(len(held_out)), key=method_scores.__getitem__, reverse=True)
            responders[method] += sum(int(held_out[i][RESPONSE]) for i in order[:budget])
    return contacts, responders


def verdict(question, model, baseline):
    difference = model - baseline
    if difference:
        direction = "more" if difference > 0 else "fewer"
        answer = "Yes" if difference > 0 else "No"
        print(f"{question} {answer}. The response model found "
              f"{abs(difference)} {direction} recorded responders at the same budget.")
    else:
        print(f"{question} Both lists found the same number of recorded responders.")


def main():
    customers = load_customers()
    contacts, (richest, current, model) = race(split_folds(customers))
    response_rate = mean(row[RESPONSE] for row in customers)
    print("Sam's campaign contact list")
    print(f"Historical test on {len(customers):,} distinct records "
          f"({response_rate:.1%} responded overall).")
    print(f"Each method gets {contacts} contacts, about {CONTACT_FRACTION:.0%} of the list.")
    print("The model learns from four groups and scores the fifth, rotating through all five.")
    print("The current rule gives equal weight to spending rank and past campaign acceptance rank.")
    print()
    for name, count in (
        ("Highest income", richest),
        ("Highest spending and past acceptances", current),
        ("Response model", model),
    ):
        print(f"{name:<43} {count:>3} of {contacts} responded ({count / contacts:.1%})")
    print()
    verdict("Did the model beat contacting the richest customers?", model, richest)
    verdict("Did the model beat the spending and past-acceptance rule?", model, current)
    print()
    print("This compares recorded campaign responses. A live test would measure extra "
          "sales, retention, and profit from contacting each list.")


if __name__ == "__main__":
    main()
