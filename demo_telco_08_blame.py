"""Compare one-customer-fact churn predictions and observed internet churn."""

import csv
import math
import random
from bisect import bisect_right
from collections import Counter
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"


def value_for(row, column):
    value = row[column].strip()
    if value in {"", "?"}:
        return None
    return float(value) if column[0].isupper() else value


def tally(rows, group):
    totals = Counter()
    departures = Counter()
    for row in rows:
        key = group(row)
        totals[key] += 1
        departures[key] += row["churn"] == "Yes"
    return totals, departures


def log_loss(probability, departed):
    return -math.log2(probability if departed else 1 - probability)


def rank_facts(rows, columns):
    """Score each fact by its reduction in held-out binary log loss."""
    random.Random(42).shuffle(rows)
    scores = Counter()
    for fold in range(5):
        training = [row for i, row in enumerate(rows) if i % 5 != fold]
        testing = rows[fold::5]
        baseline = sum(row["churn"] == "Yes" for row in training) / len(training)
        baseline_loss = sum(log_loss(baseline, row["churn"] == "Yes") for row in testing)
        for column in columns:
            cuts = []
            if column[0].isupper():
                values = sorted(
                    value for row in training if (value := value_for(row, column)) is not None
                )
                if values:
                    cuts = sorted({values[len(values) * i // 5] for i in range(1, 5)})

            def group(row):
                value = value_for(row, column)
                return bisect_right(cuts, value) if cuts and value is not None else value

            totals, departures = tally(training, group)
            loss = 0.0
            for row in testing:
                key = group(row)
                # Smooth small groups toward the training-set churn rate.
                probability = (departures[key] + 2 * baseline) / (totals[key] + 2)
                loss += log_loss(probability, row["churn"] == "Yes")
            scores[column] += (baseline_loss - loss) / len(rows)
    return scores.most_common()


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = [
            name for name in reader.fieldnames
            if name not in {"customerID", "churn"} and not name.endswith(("+", "-", "X"))
        ]
        rows = [row for row in reader if row["churn"] in {"Yes", "No"}]

    winner, _ = rank_facts(rows, columns)[0]
    labels = {"contract": "contract term", "tenure": "time with the company"}
    print(f"1. The most informative single fact is {labels.get(winner, winner)}.")
    print("   It gave the best churn predictions on customers held out from training.")
    totals, departures = tally(rows, lambda row: value_for(row, winner))
    if winner == "contract":
        for key in ("Month_to_month", "One_year", "Two_year"):
            print(f"   {key.replace('_', ' ').capitalize()} customers: "
                  f"{departures[key] / totals[key]:.1%} left ({departures[key]:,}/{totals[key]:,}).")

    totals, departures = tally(rows, lambda row: value_for(row, "internetService"))
    print("\n2. Fiber customers left more often than DSL customers in this data.")
    for key, label in (("Fiber_optic", "Fiber"), ("DSL", "DSL"), ("No", "No internet service")):
        print(f"   {label}: {departures[key] / totals[key]:.1%} left "
              f"({departures[key]:,}/{totals[key]:,}).")
    print("   The data records service type. Actual speeds and the effect of upgrading")
    print("   a customer to fiber are unknown.")


if __name__ == "__main__":
    main()
