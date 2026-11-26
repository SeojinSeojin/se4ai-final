"""Compare individual predictors of churn and summarize churn by internet service."""

import csv
import math
import random
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MISSING = {"", "?"}


def read_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        # Customer IDs identify records, and churn is the outcome even without a suffix.
        features = [
            name for name in reader.fieldnames
            if name not in {"customerID", "churn"} and not name.endswith("X")
        ]
        rows = [
            {name: value.strip() for name, value in row.items()}
            for row in reader
        ]
    return features, [row for row in rows if row["churn"] in {"Yes", "No"}]


def numeric_cutoffs(training, feature):
    values = sorted(
        float(row[feature]) for row in training if row[feature] not in MISSING
    )
    return sorted({values[len(values) * part // 5] for part in range(1, 5)}) if values else []


def group_for(row, feature, cutoffs):
    value = row[feature]
    if value in MISSING:
        return None
    if cutoffs is not None:
        return bisect_left(cutoffs, float(value))
    return value


def summarize(rows, group):
    counts = defaultdict(lambda: [0, 0])
    for row in rows:
        counts[group(row)][0] += row["churn"] == "Yes"
        counts[group(row)][1] += 1
    return counts


def prediction_loss(probability, row):
    return -math.log(probability if row["churn"] == "Yes" else 1 - probability)


def rank_features(rows, features):
    shuffled = rows.copy()
    random.Random(42).shuffle(shuffled)
    folds = [shuffled[index::5] for index in range(5)]
    losses = dict.fromkeys(features, 0.0)
    baseline_loss = 0.0

    for index, testing in enumerate(folds):
        training = [row for number, fold in enumerate(folds) if number != index for row in fold]
        baseline = sum(row["churn"] == "Yes" for row in training) / len(training)
        baseline_loss += sum(prediction_loss(baseline, row) for row in testing)
        for feature in features:
            cutoffs = numeric_cutoffs(training, feature) if feature[0].isupper() else None
            counts = summarize(training, lambda row: group_for(row, feature, cutoffs))
            for row in testing:
                group = group_for(row, feature, cutoffs)
                left, total = counts.get(group, (0, 0))
                # Pull small groups toward the overall rate. Unseen groups use that rate.
                probability = (left + 10 * baseline) / (total + 10)
                losses[feature] += prediction_loss(probability, row)

    return min(losses, key=losses.get), baseline_loss, losses


def show_rates(rows, feature, labels):
    counts = summarize(rows, lambda row: row[feature])
    for value in labels:
        left, total = counts[value]
        print(f"  {labels[value]}: {left / total:.1%} left ({left:,} of {total:,})")
    return counts


def main():
    features, rows = read_customers()
    winner, baseline_loss, losses = rank_features(rows, features)
    improvement = 1 - losses[winner] / baseline_loss
    label = {"contract": "contract term"}.get(winner, winner.rstrip("+-"))
    print(f"1. The most informative single customer fact is {label}.")
    print(f"   It reduced prediction error by {improvement:.1%} compared with using")
    print("   the overall churn rate, when tested on customers held out from training.")
    if winner == "contract":
        show_rates(rows, winner, {
            "Month_to_month": "Month-to-month",
            "One_year": "One-year contract",
            "Two_year": "Two-year contract",
        })

    print()
    print("2. Fiber customers left more often than DSL customers in this dataset.")
    counts = show_rates(rows, "internetService", {
        "Fiber_optic": "Fiber",
        "DSL": "DSL",
        "No": "No internet service",
    })
    fiber_left, fiber_total = counts["Fiber_optic"]
    dsl_left, dsl_total = counts["DSL"]
    gap = 100 * (fiber_left / fiber_total - dsl_left / dsl_total)
    print(f"   The fiber churn rate was {gap:.1f} percentage points higher than DSL.")
    print("   The data records service type only. Actual speeds and the effect of")
    print("   upgrading a customer on their likelihood of leaving are unknown.")


if __name__ == "__main__":
    main()
