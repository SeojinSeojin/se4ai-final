"""Compare three customer contact lists at the same budget."""
import csv
import math
import random
from bisect import bisect_left, bisect_right
from pathlib import Path
from statistics import mean, median, pstdev


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
TARGET = "RESPONSE+"
INCOME = "INCOME"
SPEND = "MNTTOTAL"
PAST_YES = "ACCEPTEDCMPOVERALL"
FOLDS = 5
CONTACT_SHARE = 0.20


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        customers = []
        for row in reader:
            if row[TARGET] == "?":
                continue
            customers.append({
                name: None if value == "?" else (
                    float(value) if name[0].isupper() else value
                )
                for name, value in row.items()
                if not name.endswith("X")
            })
    return customers


def stratified_folds(customers):
    rng = random.Random(42)
    folds = [[] for _ in range(FOLDS)]
    offset = 0
    for outcome in (0, 1):
        group = [row for row in customers if row[TARGET] == outcome]
        rng.shuffle(group)
        for index, row in enumerate(group, offset):
            folds[index % FOLDS].append(row)
        offset += len(group)
    for fold in folds:
        # Give all rules the same seeded, outcome-independent tie-break order.
        rng.shuffle(fold)
    return folds


def feature_columns(training):
    # Use customer history, excluding campaign outcome and campaign accounting.
    columns = []
    for name in training[0]:
        if name in {TARGET, "Z_COSTCONTACT", "Z_REVENUE"}:
            continue
        observed = [row[name] for row in training if row[name] is not None]
        if not observed:
            continue
        if name[0].isupper():
            center = mean(observed)
            scale = pstdev(observed)
            if scale:
                fill = median(observed)
                columns.append(
                    lambda row, n=name, f=fill, c=center, s=scale:
                    ((f if row[n] is None else row[n]) - c) / s
                )
        else:
            for category in sorted(set(observed)):
                columns.append(
                    lambda row, n=name, c=category: float(row[n] == c)
                )
    return columns


def fit_response_ranker(training):
    columns = feature_columns(training)

    def vector(row):
        return [1.0] + [column(row) for column in columns]

    examples = [(vector(row), row[TARGET]) for row in training]
    weights = [0.0] * (len(columns) + 1)
    # Batch gradient descent for logistic regression with L2 regularization.
    for _ in range(160):
        gradient = [0.0] * len(weights)
        for values, outcome in examples:
            linear = sum(w * x for w, x in zip(weights, values))
            probability = 1 / (1 + math.exp(-max(-50, min(50, linear))))
            error = probability - outcome
            for index, value in enumerate(values):
                gradient[index] += error * value
        for index, total in enumerate(gradient):
            penalty = 0.05 * weights[index] if index else 0
            weights[index] -= 0.2 * (total / len(examples) + penalty)

    def score(row):
        return sum(w * x for w, x in zip(weights, vector(row)))

    return score


def percentile_scorer(training, name):
    values = sorted(row[name] for row in training if row[name] is not None)

    def score(row):
        value = row[name]
        if value is None or not values:
            return 0.0
        return (bisect_left(values, value) + bisect_right(values, value)) / (
            2 * len(values)
        )

    return score


def contact_lists(folds):
    selected = {"Response model": [], "Richest customers": [], "Spend + past yeses": []}
    for index, held_out in enumerate(folds):
        training = [
            row for fold_index, fold in enumerate(folds)
            if fold_index != index for row in fold
        ]
        spend_rank = percentile_scorer(training, SPEND)
        past_yes_rank = percentile_scorer(training, PAST_YES)
        rules = {
            "Response model": fit_response_ranker(training),
            "Richest customers": lambda row: (
                row[INCOME] if row[INCOME] is not None else -math.inf
            ),
            "Spend + past yeses": lambda row: spend_rank(row) + past_yes_rank(row),
        }
        budget = round(len(held_out) * CONTACT_SHARE)
        for name, score in rules.items():
            selected[name].extend(sorted(held_out, key=score, reverse=True)[:budget])
    return selected


def responder_count(rows):
    return sum(row[TARGET] == 1 for row in rows)


def main():
    customers = load_customers()
    lists = contact_lists(stratified_folds(customers))
    budget = len(lists["Response model"])
    print(f"Campaign backtest on {len(customers):,} customers with known outcomes")
    print(f"Equal budget of {budget:,} contacts per rule (about {CONTACT_SHARE:.0%}).")
    print("Each customer was scored using a model trained on other customers.")
    print("The current rule gives equal weight to spending rank and past yeses rank.")
    print()
    for name, rows in lists.items():
        count = responder_count(rows)
        print(f"{name:<21} {count:>3} responders out of {budget} ({count / budget:.1%})")

    model_count = responder_count(lists["Response model"])
    for question, baseline in (
        ("Does the model beat contacting the richest customers?", "Richest customers"),
        ("Does it beat contacting high spenders with more past yeses?", "Spend + past yeses"),
    ):
        difference = model_count - responder_count(lists[baseline])
        if difference > 0:
            answer = f"Yes. It picked {difference} more responders"
        elif difference < 0:
            answer = f"No. It picked {-difference} fewer responders"
        else:
            answer = "They tied. Both picked the same number of responders"
        print(f"\n{question}\n{answer} at the same budget in this backtest.")

    print("\nThese results measure recorded campaign response. Future purchases,")
    print("customer retention, and the extra sales caused by contacting people")
    print("would need to be measured in a live campaign.")


if __name__ == "__main__":
    main()
