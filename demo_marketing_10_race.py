"""Compare three contact lists against recorded campaign responses."""

from itertools import groupby
from math import exp, log
from pathlib import Path
from random import Random

import ezr


FOLDS = 5
CONTACT_SHARE = 0.10
FEATURES = (
    "INCOME", "RECENCY", "MNTTOTAL", "MNTWINES", "MNTMEATPRODUCTS",
    "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+",
    "NUMWEBVISITSMONTH+", "CUSTOMER_DAYS+", "ACCEPTEDCMPOVERALL",
    "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3", "ACCEPTEDCMP4",
    "ACCEPTEDCMP5",
)


def percentiles(values):
    """Give tied values the same rank and put unknown values last."""
    known = sorted((value, i) for i, value in enumerate(values) if value != "?")
    ranks = [0.0] * len(values)
    start = 0
    for _, group in groupby(known, key=lambda pair: pair[0]):
        tied = list(group)
        rank = (start + (len(tied) + 1) / 2) / len(known)
        for _, i in tied:
            ranks[i] = rank
        start += len(tied)
    return ranks


def fit_response(training, positions, response):
    """Fit a small regularized logistic model with training-only scaling."""
    summaries = [
        ezr.adds((row[pos] for row in training), ezr.Num(name, pos))
        for name, pos in zip(FEATURES, positions)
    ]

    def features(row):
        return [
            0.0 if row[col.at] == "?" else 2 * ezr.norm(col, row[col.at]) - 1
            for col in summaries
        ]

    samples = [(features(row), row[response]) for row in training]
    weights = [0.0] * len(summaries)
    positives = sum(label for _, label in samples)
    intercept = log((positives + 0.5) / (len(samples) - positives + 0.5))

    def score(xs):
        return intercept + sum(w * x for w, x in zip(weights, xs))

    for _ in range(220):
        gradient = [0.0] * len(weights)
        bias_gradient = 0.0
        for xs, label in samples:
            error = 1 / (1 + exp(-score(xs))) - label
            bias_gradient += error
            for i, x in enumerate(xs):
                gradient[i] += error * x
        intercept -= 0.5 * bias_gradient / len(samples)
        for i, slope in enumerate(gradient):
            weights[i] -= 0.5 * (slope / len(samples) + 0.01 * weights[i])

    return lambda row: score(features(row))


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    data = ezr.csv(str(path))
    header = next(data)
    columns = {name: i for i, name in enumerate(header) if not name.endswith("X")}
    response = columns["RESPONSE+"]
    income = columns["INCOME"]
    spend = columns["MNTTOTAL"]
    past_accepts = columns["ACCEPTEDCMPOVERALL"]
    positions = [columns[name] for name in FEATURES]
    rows = [row for row in data if row[response] in (0, 1)]

    # Share the same shuffled order across strategies to break score ties.
    Random(42).shuffle(rows)
    folds = [rows[i::FOLDS] for i in range(FOLDS)]
    counts = [0, 0, 0]
    contacts = 0
    for i, test in enumerate(folds):
        training = [row for j, fold in enumerate(folds) if i != j for row in fold]
        predict = fit_response(training, positions, response)
        spending_rank = percentiles([row[spend] for row in test])
        acceptance_rank = percentiles([row[past_accepts] for row in test])
        scores = (
            [row[income] if row[income] != "?" else float("-inf") for row in test],
            [a + b for a, b in zip(spending_rank, acceptance_rank)],
            [predict(row) for row in test],
        )
        budget = max(1, round(CONTACT_SHARE * len(test)))
        contacts += budget
        for strategy, values in enumerate(scores):
            selected = sorted(range(len(test)), key=values.__getitem__, reverse=True)[:budget]
            counts[strategy] += sum(test[j][response] for j in selected)

    print("Sam's contact-list comparison")
    print(f"Each strategy gets {contacts} contacts across {len(rows):,} customers "
          f"(about {CONTACT_SHARE:.0%}).")
    print("Every customer was scored by a model trained on other customers.")
    print("The current rule gives equal weight to rank by past spend and rank by past yeses.")
    print()
    names = ("Richest customers first", "Most spent and most past yeses", "Response model")
    for name, count in zip(names, counts):
        print(f"{name:<33} {count:>3}/{contacts} responded ({count / contacts:.1%})")
    print()

    questions = (
        "Does the model beat contacting the richest customers?",
        "Does the model find more responders than the current rule?",
    )
    for question, baseline in zip(questions, counts):
        difference = counts[2] - baseline
        if difference:
            verdict = "Yes" if difference > 0 else "No"
            direction = "more" if difference > 0 else "fewer"
            print(f"{question} {verdict}, {abs(difference)} {direction} at the same budget.")
        else:
            print(f"{question} No, both found the same number.")
    print()
    print("This comparison assumes the customer history was available before the campaign.")
    print("The figures describe past campaign responses. A randomized mailing or phone test "
          "could measure extra purchases and whether customers stay longer.")


if __name__ == "__main__":
    main()
