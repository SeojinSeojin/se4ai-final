"""Compare three contact lists against observed campaign responses."""
import csv
import math
import random
from pathlib import Path
from statistics import median


FEATURES = (
    "RECENCY", "CUSTOMER_DAYS+", "ACCEPTEDCMPOVERALL", "MNTTOTAL",
    "INCOME", "KIDHOME", "TEENHOME", "NUMCATALOGPURCHASES+",
    "NUMWEBPURCHASES+", "NUMSTOREPURCHASES+", "NUMWEBVISITSMONTH+",
    "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3", "ACCEPTEDCMP4",
    "ACCEPTEDCMP5",
)
RESPONSE = "RESPONSE+"
BUDGET = 0.15


def load_rows():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    with path.open(newline="", encoding="utf-8-sig") as source:
        rows = [
            {
                name: None if value == "?" else float(value) if name[0].isupper() else value
                for name, value in row.items()
                if not name.endswith("X")
            }
            for row in csv.DictReader(source)
        ]
    return [row for row in rows if row[RESPONSE] is not None]


def percentile_ranks(rows, column):
    """Give ties the same rank and place missing values last."""
    ordered = sorted(
        (index for index, row in enumerate(rows) if row[column] is not None),
        key=lambda index: rows[index][column],
    )
    ranks = [0.0] * len(rows)
    start = 0
    while start < len(ordered):
        stop = start + 1
        while stop < len(ordered) and rows[ordered[stop]][column] == rows[ordered[start]][column]:
            stop += 1
        for index in ordered[start:stop]:
            ranks[index] = (start + stop + 1) / (2 * len(ordered))
        start = stop
    return ranks


def score_fold(train, test):
    """Fit L2-regularized logistic regression using the training rows alone."""
    transforms = []
    for name in FEATURES:
        values = [row[name] for row in train if row[name] is not None]
        fill = median(values) if values else 0.0
        logged = [math.log1p(row[name] if row[name] is not None else fill) for row in train]
        center = sum(logged) / len(logged)
        scale = math.sqrt(sum((value - center) ** 2 for value in logged) / len(logged))
        transforms.append((name, fill, center, scale or 1.0))

    def encode(row):
        return [1.0] + [
            (math.log1p(row[name] if row[name] is not None else fill) - center) / scale
            for name, fill, center, scale in transforms
        ]

    examples = [(encode(row), row[RESPONSE]) for row in train]
    weights = [0.0] * (len(FEATURES) + 1)
    for _ in range(200):
        gradient = [0.0] * len(weights)
        for features, actual in examples:
            logit = sum(weight * value for weight, value in zip(weights, features))
            predicted = 1 / (1 + math.exp(-max(-40, min(40, logit))))
            for index, value in enumerate(features):
                gradient[index] += (predicted - actual) * value
        for index in range(len(weights)):
            penalty = 0.01 * weights[index] if index else 0.0
            weights[index] -= 0.2 * (gradient[index] / len(examples) + penalty)
    return [sum(weight * value for weight, value in zip(weights, encode(row))) for row in test]


def response_scores(rows, order):
    folds = [[] for _ in range(5)]
    for response in (0, 1):
        group = [index for index in order if rows[index][RESPONSE] == response]
        for position, index in enumerate(group):
            folds[position % len(folds)].append(index)
    scores = [0.0] * len(rows)
    for fold, test_ids in enumerate(folds):
        train = [rows[index] for number, ids in enumerate(folds) if number != fold for index in ids]
        for index, score in zip(test_ids, score_fold(train, [rows[index] for index in test_ids])):
            scores[index] = score
    return scores


def main():
    rows = load_rows()
    order = list(range(len(rows)))
    random.Random(10).shuffle(order)
    contacts = max(1, int(BUDGET * len(rows)))
    income = percentile_ranks(rows, "INCOME")
    spend = percentile_ranks(rows, "MNTTOTAL")
    past_yes = percentile_ranks(rows, "ACCEPTEDCMPOVERALL")
    current = [(amount + accepted) / 2 for amount, accepted in zip(spend, past_yes)]
    model = response_scores(rows, order)

    print(f"Sam, I assumed we can afford {contacts:,} contacts, about {BUDGET:.0%} of the "
          f"{len(rows):,} customers with a recorded campaign outcome.")
    print("I ranked the same customers three ways. The prediction for each customer came "
          "from a model trained on other customers.")
    print("I gave total spend and past yeses equal weight after converting both to percentile ranks.")
    print()
    results = []
    for label, scores in (
        ("Richest customers", income),
        ("Highest spend and most past yeses", current),
        ("Predicted most likely to say yes", model),
    ):
        selected = sorted(order, key=scores.__getitem__, reverse=True)[:contacts]
        yes = sum(rows[index][RESPONSE] == 1 for index in selected)
        results.append(yes)
        print(f"{label:<37} {yes:>3} yeses out of {contacts:,} ({yes / contacts:.1%})")

    print()
    for question, baseline in (
        ("Is this better than contacting the richest customers?", results[0]),
        ("Does this find more responders than using spend and past yeses?", results[1]),
    ):
        difference = results[2] - baseline
        comparison = (
            f"Yes. The model found {difference} more responders."
            if difference > 0 else
            f"No. The model found {-difference} fewer responders."
            if difference < 0 else
            "They found the same number of responders."
        )
        print(question)
        print(comparison)
    print()
    print("This comparison measures yeses to a recorded campaign. Extra purchases, "
          "customer retention, and the effect of mail or phone contact would need a separate test.")


if __name__ == "__main__":
    main()
