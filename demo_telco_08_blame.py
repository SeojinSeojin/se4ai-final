import csv
import math
import random
from bisect import bisect_left
from collections import Counter
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUTCOME = "churn"


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        features = [
            name for name in reader.fieldnames
            if name not in {OUTCOME, "customerID"} and not name.endswith("X")
        ]
        customers = [
            {name: value.strip() if value else "?" for name, value in row.items()}
            for row in reader
        ]
    return features, [row for row in customers if row[OUTCOME] in {"Yes", "No"}]


def groups_for(feature, training):
    if not feature[0].isupper():
        return lambda value: value
    values = sorted(float(row[feature]) for row in training if row[feature] != "?")
    # Fit up to ten roughly equal-sized bins using only the training customers.
    cuts = sorted({values[len(values) * i // 10] for i in range(1, 10)}) if values else []
    return lambda value: "?" if value == "?" else bisect_left(cuts, float(value))


def log_loss(row, probability):
    return -math.log2(probability if row[OUTCOME] == "Yes" else 1 - probability)


def rank_facts(features, customers):
    shuffled = customers[:]
    random.Random(42).shuffle(shuffled)
    folds = [shuffled[i::5] for i in range(5)]
    gains = Counter()
    for i, testing in enumerate(folds):
        training = [row for j, fold in enumerate(folds) if j != i for row in fold]
        baseline = sum(row[OUTCOME] == "Yes" for row in training) / len(training)
        baseline_loss = sum(log_loss(row, baseline) for row in testing)
        for feature in features:
            group = groups_for(feature, training)
            totals = Counter()
            left = Counter()
            for row in training:
                key = group(row[feature])
                totals[key] += 1
                left[key] += row[OUTCOME] == "Yes"
            loss = 0
            for row in testing:
                key = group(row[feature])
                # Pull small groups toward the overall rate to avoid extreme estimates.
                probability = (left[key] + 2 * baseline) / (totals[key] + 2)
                loss += log_loss(row, probability)
            gains[feature] += baseline_loss - loss
    return gains.most_common()


def churn_summary(rows):
    left = sum(row[OUTCOME] == "Yes" for row in rows)
    return f"{left / len(rows):.1%} ({left:,} of {len(rows):,})" if rows else "no customers"


def main():
    features, customers = read_customers()
    best_fact, _ = rank_facts(features, customers)[0]
    best_label = "Contract type" if best_fact == "contract" else best_fact.rstrip("+-")
    print(f"1. {best_label} tells us the most about who is likely to leave.")
    print("   It gave the best predictions on customers held out of fitting, using one fact at a time.")
    for value in sorted({row[best_fact] for row in customers}):
        rows = [row for row in customers if row[best_fact] == value]
        print(f"   {value.replace('_', ' ')}: {churn_summary(rows)} left")

    fiber = [row for row in customers if row["internetService"] == "Fiber_optic"]
    dsl = [row for row in customers if row["internetService"] == "DSL"]
    no_internet = [row for row in customers if row["internetService"] == "No"]
    print("\n2. Fiber customers left more often than DSL customers in this dataset.")
    print(f"   Fiber: {churn_summary(fiber)} left")
    print(f"   DSL: {churn_summary(dsl)} left")
    print(f"   No internet service: {churn_summary(no_internet)} left")
    print("   Comparing customers with the same contract type:")
    for contract in sorted({row["contract"] for row in fiber + dsl} - {"?"}):
        fiber_rows = [row for row in fiber if row["contract"] == contract]
        dsl_rows = [row for row in dsl if row["contract"] == contract]
        print(f"   {contract.replace('_', ' ')}: fiber {churn_summary(fiber_rows)}, "
              f"DSL {churn_summary(dsl_rows)}")
    print("   The data records service type, so we cannot tell whether speed itself changes churn.")


if __name__ == "__main__":
    main()
