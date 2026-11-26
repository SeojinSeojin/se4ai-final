"""Compare three mailing lists on the same held-out campaign records."""

import csv
import math
import random
from pathlib import Path
from statistics import mean, median, pstdev


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CAMPAIGNS = tuple(f"ACCEPTEDCMP{i}" for i in range(1, 6))
FEATURES = (
    "INCOME", "RECENCY", "KIDHOME", "TEENHOME", "MNTTOTAL",
    "MNTWINES", "MNTMEATPRODUCTS", "ACCEPTEDCMPOVERALL", *CAMPAIGNS,
)
LOG_FEATURES = {"INCOME", "MNTTOTAL", "MNTWINES", "MNTMEATPRODUCTS"}
TARGET = "RESPONSE+"


def load_rows():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        columns = next(reader)
        for values in reader:
            row = {}
            for name, value in zip(columns, values):
                name, value = name.strip(), value.strip()
                if name.endswith("X"):
                    continue
                if value in {"?", ""}:
                    row[name] = None
                else:
                    row[name] = float(value) if name[0].isupper() else value
            if row[TARGET] in (0, 1):
                yield row


def split_rows(rows):
    """Reserve 30% of each response class for the comparison."""
    rng = random.Random(42)
    train, test = [], []
    for response in (0, 1):
        group = [row for row in rows if row[TARGET] == response]
        rng.shuffle(group)
        cutoff = round(len(group) * 0.30)
        test.extend(group[:cutoff])
        train.extend(group[cutoff:])
    rng.shuffle(test)
    return train, test


def feature_value(row, name):
    value = row[name]
    if value is not None and name in LOG_FEATURES:
        return math.log1p(value)
    return value


def fit_ranker(train):
    # Learn all preprocessing and model weights from the training rows.
    preprocessing = []
    for name in FEATURES:
        known = [value for row in train if (value := feature_value(row, name)) is not None]
        fill = median(known) if known else 0.0
        values = [fill if (value := feature_value(row, name)) is None else value
                  for row in train]
        preprocessing.append((name, fill, mean(values), pstdev(values) or 1.0))

    def encode(row):
        features = [1.0]
        for name, fill, center, scale in preprocessing:
            value = feature_value(row, name)
            features.append(((fill if value is None else value) - center) / scale)
        return features

    examples = [(encode(row), row[TARGET]) for row in train]
    weights = [0.0] * (len(FEATURES) + 1)
    for _ in range(300):
        gradient = [0.0] * len(weights)
        for features, response in examples:
            log_odds = sum(weight * value for weight, value in zip(weights, features))
            probability = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, log_odds))))
            error = probability - response
            for i, value in enumerate(features):
                gradient[i] += error * value
        for i, total in enumerate(gradient):
            penalty = 0.02 * weights[i] if i else 0.0
            weights[i] -= 0.2 * (total / len(examples) + penalty)

    def score(row):
        return sum(weight * value for weight, value in zip(weights, encode(row)))

    return score


def percentile_ranks(rows, name):
    """Give tied values the same rank and put unknown values last."""
    ordered = sorted((row[name], i) for i, row in enumerate(rows) if row[name] is not None)
    ranks = [0.0] * len(rows)
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and ordered[end][0] == ordered[start][0]:
            end += 1
        rank = (start + end + 1) / (2 * len(ordered))
        for _, i in ordered[start:end]:
            ranks[i] = rank
        start = end
    return ranks


def main():
    train, test = split_rows(list(load_rows()))
    budget = max(1, round(len(test) * 0.10))
    score = fit_ranker(train)
    spend_rank = percentile_ranks(test, "MNTTOTAL")
    yes_rank = percentile_ranks(test, "ACCEPTEDCMPOVERALL")

    def select(scores):
        order = sorted(range(len(test)), key=scores.__getitem__, reverse=True)
        return [test[i] for i in order[:budget]]

    lists = [
        ("Income only", select(percentile_ranks(test, "INCOME"))),
        ("Past spending + past yeses", select([a + b for a, b in zip(spend_rank, yes_rank)])),
        ("Recommended response ranking", select([score(row) for row in test])),
    ]
    print("Where should Sam spend the contact budget?")
    print(f"We learned from {len(train):,} customers and compared the three rules on "
          f"the same {len(test):,} other customers.")
    print(f"Each rule got {budget} contacts (about 10% of the comparison group).")
    print(f"The recorded campaign response rate across that group was "
          f"{mean(row[TARGET] for row in test):.1%}.")
    print("The current rule gives equal weight to each customer's rank by past "
          "spending and by number of past campaign yeses.")
    print()
    counts = []
    for label, contacts in lists:
        count = sum(row[TARGET] == 1 for row in contacts)
        counts.append(count)
        print(f"{label:30} {count:2}/{budget} said yes ({count / budget:.1%})")

    def answer(question, baseline):
        difference = counts[2] - baseline
        if difference > 0:
            outcome = f"Yes. The recommended list found {difference} more responders"
        elif difference < 0:
            outcome = f"No. The recommended list found {-difference} fewer responders"
        else:
            outcome = "The two lists found the same number of responders"
        print(f"{question} {outcome} at the same contact budget.")

    print()
    answer("Better than contacting the richest customers?", counts[0])
    answer("More responders than ranking by spending and past yeses?", counts[1])
    print()
    print("The recommended ranking uses earlier spending, time since the last purchase, "
          "past campaign answers, income and household information.")
    print("These results count recorded campaign yeses. Additional purchases and "
          "long-term retention would need follow-up measurement.")


if __name__ == "__main__":
    main()
