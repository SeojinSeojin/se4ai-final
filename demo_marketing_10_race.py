"""Compare three contact lists against recorded campaign responses."""

import csv
import math
import random
from bisect import bisect_left, bisect_right
from pathlib import Path
from statistics import mean


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
PURCHASES = (
    "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+",
)
FEATURES = (
    "INCOME", "RECENCY", "MNTTOTAL", "ACCEPTEDCMPOVERALL", "MNTWINES",
    "NUMDEALSPURCHASES+", *PURCHASES, "NUMWEBVISITSMONTH+", "CUSTOMER_DAYS+",
)


def parse(name, value):
    value = value.strip()
    if value in ("", "?"):
        return None
    return float(value) if name[0].isupper() else value


def load_data():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        names = [name for name in reader.fieldnames if not name.endswith("X")]
        records = [tuple(parse(name, row[name]) for name in names) for row in reader]
    unique = dict.fromkeys(records)
    rows = [dict(zip(names, record)) for record in unique]
    labeled = [row for row in rows if row[RESPONSE] in (0, 1)]
    return labeled, len(records) - len(unique), len(rows) - len(labeled)


def percentile(value, reference, missing):
    if value is None or not reference:
        return missing
    left = bisect_left(reference, value)
    right = bisect_right(reference, value)
    return (left + right) / (2 * len(reference))


def sigmoid(score):
    return 1 / (1 + math.exp(-score))


def fit_response_model(rows, rank):
    # Percentile scaling limits the influence of extreme amounts. Missing
    # predictors receive the middle percentile for model scoring.
    def design(row):
        return [1.0] + [2 * rank(row, name, 0.5) - 1 for name in FEATURES]

    samples = [(design(row), row[RESPONSE]) for row in rows]
    weights = [0.0] * (len(FEATURES) + 1)
    for _ in range(400):
        gradient = [0.0] * len(weights)
        for values, response in samples:
            error = sigmoid(sum(w * x for w, x in zip(weights, values))) - response
            for index, value in enumerate(values):
                gradient[index] += error * value
        for index, weight in enumerate(weights):
            penalty = 0.01 * weight if index else 0
            weights[index] -= 0.8 * (gradient[index] / len(samples) + penalty)

    return lambda row: sum(w * x for w, x in zip(weights, design(row)))


def summarize(rows):
    # These sales channels are distinct. Deal purchases can overlap them.
    purchases = [sum(row[name] for name in PURCHASES) for row in rows
                 if all(row[name] is not None for name in PURCHASES)]
    tenure = [row["CUSTOMER_DAYS+"] for row in rows
              if row["CUSTOMER_DAYS+"] is not None]
    return int(sum(row[RESPONSE] for row in rows)), purchases, tenure


def describe_average(values):
    return f"{mean(values):.1f} (records with data: {len(values)})" if values else "unavailable"


def compare(model, baseline, label):
    difference = model - baseline
    if difference > 0:
        print(f"Yes on response. The model found {difference} more responders than {label}.")
    elif difference < 0:
        print(f"No on response. The model found {-difference} fewer responders than {label}.")
    else:
        print(f"Tied on response. Both lists found {model} responders.")


def main():
    rows, duplicates, unlabeled = load_data()
    random.Random(42).shuffle(rows)
    split = round(0.70 * len(rows))
    training, holdout = rows[:split], rows[split:]
    budget = max(1, int(0.20 * len(holdout)))

    references = {name: sorted(row[name] for row in training if row[name] is not None)
                  for name in FEATURES}

    def rank(row, name, missing=0.0):
        return percentile(row[name], references[name], missing)

    model = fit_response_model(training, rank)
    strategies = (
        ("Richest customers", lambda row: rank(row, "INCOME", -1.0)),
        ("Highest past spend and campaign acceptances",
         lambda row: rank(row, "MNTTOTAL") + rank(row, "ACCEPTEDCMPOVERALL")),
        ("Predicted campaign response", model),
    )

    print("Sam's contact-list comparison")
    print(f"Trained on {len(training):,} records and evaluated on {len(holdout):,} held-out records.")
    print(f"Each strategy gets {budget} contacts, about 20% of the holdout.")
    print(f"Removed {duplicates} exact repeat rows and skipped {unlabeled} distinct rows without a known response.")
    print("The current rule gives past spending and past acceptances equal weight by percentile.")
    print("The model uses customer history and was fitted before scoring the holdout.")
    print("Score ties follow the same seeded shuffle for all lists.")

    results = []
    for label, score in strategies:
        selected = sorted(holdout, key=score, reverse=True)[:budget]
        responders, purchases, tenure = summarize(selected)
        results.append(responders)
        print(f"\n{label}")
        print(f"  Campaign responders: {responders}/{budget} ({responders / budget:.1%})")
        print(f"  Average past purchases across web, catalog and store: {describe_average(purchases)}")
        print(f"  Average customer tenure in days: {describe_average(tenure)}")

    richest, current, predicted = results
    print("\n1. Is this better than contacting the richest customers?")
    compare(predicted, richest, "the richest-customer list")
    print("\n2. Does this find more responders than our current rule?")
    compare(predicted, current, "the past-spend and past-acceptance list")
    print("\nThese results describe one historical campaign split. Past purchases and")
    print("tenure describe each list's history. Future buying, retention and extra")
    print("sales caused by mail or phone would need follow-up measurement.")


if __name__ == "__main__":
    main()
