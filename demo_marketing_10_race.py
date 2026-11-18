"""Compare three ways to fill the same campaign contact list."""

import csv
import math
import random
from bisect import bisect_left, bisect_right
from pathlib import Path
from statistics import mean, median, pstdev


CONTACT_SHARE = 0.10
FOLDS = 5
RESPONSE = "RESPONSE+"
# Use customer information assumed to be available before the campaign.
FEATURES = (
    "INCOME", "RECENCY", "CUSTOMER_DAYS+", "MNTTOTAL",
    "KIDHOME", "TEENHOME",
    "MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS", "MNTFISHPRODUCTS",
    "MNTSWEETPRODUCTS", "MNTGOLDPRODS",
    "NUMDEALSPURCHASES+", "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+",
    "NUMSTOREPURCHASES+", "NUMWEBVISITSMONTH+",
    "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3", "ACCEPTEDCMP4",
    "ACCEPTEDCMP5",
)


def read_customers():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    with path.open(newline="", encoding="utf-8-sig") as source:
        for raw in csv.DictReader(source):
            row = {
                name: (None if value == "?" else float(value)
                       if name[0].isupper() else value)
                for name, value in raw.items()
                if not name.endswith("X")
            }
            if row[RESPONSE] in (0, 1):
                yield row


def split_folds(customers):
    rng = random.Random(42)
    folds = [[] for _ in range(FOLDS)]
    for response in (0, 1):
        group = [row for row in customers if row[RESPONSE] == response]
        rng.shuffle(group)
        for index, row in enumerate(group):
            folds[index % FOLDS].append(row)
    for fold in folds:
        rng.shuffle(fold)
    return folds


def fit_response_model(training):
    # Estimate missing-value fills and feature scales from training rows only.
    columns = []
    for name in FEATURES:
        known = [row[name] for row in training if row[name] is not None]
        fill = median(known) if known else 0.0
        values = [fill if row[name] is None else row[name] for row in training]
        columns.append((name, fill, mean(values), pstdev(values) or 1.0))

    def features(row):
        return [1.0] + [
            ((fill if row[name] is None else row[name]) - center) / scale
            for name, fill, center, scale in columns
        ]

    examples = [(features(row), row[RESPONSE]) for row in training]
    weights = [0.0] * (len(columns) + 1)
    for _ in range(180):
        gradient = [0.0] * len(weights)
        for values, actual in examples:
            score = sum(weight * value for weight, value in zip(weights, values))
            probability = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, score))))
            for index, value in enumerate(values):
                gradient[index] += (probability - actual) * value
        for index, change in enumerate(gradient):
            penalty = 0.02 * weights[index] if index else 0.0
            weights[index] -= 0.2 * (change / len(examples) + penalty)

    def score(row):
        return sum(weight * value for weight, value in zip(weights, features(row)))

    return score


def percentile_scores(rows, name):
    known = sorted(row[name] for row in rows if row[name] is not None)
    return [
        (bisect_left(known, row[name]) + bisect_right(known, row[name]))
        / (2 * len(known)) if row[name] is not None else -1.0
        for row in rows
    ]


def responders(rows, scores, budget):
    # Fold order was shuffled once, giving every strategy the same tie-break.
    ranked = sorted(range(len(rows)), key=scores.__getitem__, reverse=True)
    return sum(int(rows[index][RESPONSE]) for index in ranked[:budget])


def main():
    customers = list(read_customers())
    folds = split_folds(customers)
    contacts = 0
    model_hits = income_hits = current_hits = 0
    for index, held_out in enumerate(folds):
        training = [row for other, fold in enumerate(folds) if other != index
                    for row in fold]
        score = fit_response_model(training)
        budget = round(CONTACT_SHARE * len(held_out))
        contacts += budget

        income = percentile_scores(held_out, "INCOME")
        spending = percentile_scores(held_out, "MNTTOTAL")
        past_yeses = percentile_scores(held_out, "ACCEPTEDCMPOVERALL")
        current = [spend + yes for spend, yes in zip(spending, past_yeses)]
        model_hits += responders(held_out, [score(row) for row in held_out], budget)
        income_hits += responders(held_out, income, budget)
        current_hits += responders(held_out, current, budget)

    print(f"Campaign targeting check on {len(customers):,} customers")
    print(f"We assumed a budget for about {CONTACT_SHARE:.0%} of customers "
          f"and gave every strategy {contacts} contacts.")
    print("We tested on five groups, each scored by a model trained on the "
          "other four. The results count actual recorded campaign yeses.")
    print("The current rule gives equal weight to customers' ranks on total "
          "past spending and number of past campaign yeses.")
    print(f"\nRecommended response model  {model_hits} yeses ({model_hits / contacts:.1%})")

    for question, baseline in (
        ("1. Is it better than contacting the richest customers?", income_hits),
        ("2. Does it find more responders than the spending and past-yes rule?",
         current_hits),
    ):
        difference = model_hits - baseline
        verdict = ("Yes" if difference > 0 else "No")
        comparison = (f"{abs(difference)} more yeses" if difference > 0 else
                      f"{abs(difference)} fewer yeses" if difference < 0 else
                      "the same number of yeses")
        print(f"\n{question}")
        print(f"{verdict}, in this test. The baseline found {baseline} yeses "
              f"({baseline / contacts:.1%}). The model found {comparison} "
              f"with the same budget.")

    print("\nUse these results to judge campaign response. Future purchases, "
          "retention, and extra responses caused by making contact would "
          "need separate measurement.")


if __name__ == "__main__":
    main()
