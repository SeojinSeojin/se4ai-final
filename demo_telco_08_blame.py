"""Answer two customer churn questions using the Telco survey data."""

import csv
import math
import random
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        # Customer ID identifies a record and is not a customer characteristic.
        features = [
            name for name in reader.fieldnames
            if name not in {"customerID", "churn"} and not name.endswith("X")
        ]
        customers = []
        for record in reader:
            if record["churn"] not in {"Yes", "No"}:
                continue
            values = {}
            for name in features:
                value = record[name].strip()
                if value in {"", "?"}:
                    values[name] = None
                else:
                    values[name] = float(value) if name[0].isupper() else value
            customers.append((values, record["churn"] == "Yes"))
    return features, customers


def rank_features(features, customers):
    """Compare one-feature predictions on the same five held-out folds."""
    shuffled = customers[:]
    random.Random(42).shuffle(shuffled)
    losses = dict.fromkeys(features, 0.0)
    for fold in range(5):
        train = [row for i, row in enumerate(shuffled) if i % 5 != fold]
        test = shuffled[fold::5]
        overall_rate = sum(left for _, left in train) / len(train)
        for name in features:
            # Learn numeric cut points from training data only. Keep binary
            # numeric variables as-is and use symbolic levels from the CSV.
            cuts = []
            if name[0].isupper():
                known = sorted(row[name] for row, _ in train if row[name] is not None)
                if len(set(known)) > 8:
                    cuts = sorted({
                        known[len(known) * i // 8] for i in range(1, 8)
                    })

            def group(value):
                return bisect_right(cuts, value) if cuts and value is not None else value

            counts = defaultdict(lambda: [0, 0])
            for row, left in train:
                bucket = counts[group(row[name])]
                bucket[0] += left
                bucket[1] += 1

            for row, left in test:
                churned, total = counts[group(row[name])]
                # Shrink small groups toward the overall training churn rate.
                rate = (churned + 10 * overall_rate) / (total + 10)
                losses[name] -= math.log(rate if left else 1 - rate)
    return sorted(features, key=losses.__getitem__)


def churn_rates(customers, feature):
    counts = defaultdict(lambda: [0, 0])
    for values, left in customers:
        group = values[feature]
        if group is not None:
            bucket = counts[group]
            bucket[0] += left
            bucket[1] += 1
    return counts


def print_rates(counts):
    for group, (churned, total) in sorted(counts.items()):
        label = str(group).replace("_", " ")
        if label == "No":
            label = "No internet service"
        print(f"  {label}: {churned / total:.1%} left ({churned:,} of {total:,})")


def main():
    features, customers = load_customers()
    winner = rank_features(features, customers)[0]
    label = {"contract": "contract type"}.get(winner, winner)
    print(f"1. The strongest single clue is {label}.")
    print("It gave the best churn predictions when each customer fact was")
    print("tested by itself on customers held out from training.")
    print_rates(churn_rates(customers, winner))

    internet = churn_rates(customers, "internetService")
    print("\n2. Did customers with fiber leave less often?")
    print_rates(internet)
    fiber_left, fiber_total = internet["Fiber_optic"]
    dsl_left, dsl_total = internet["DSL"]
    difference = 100 * (fiber_left / fiber_total - dsl_left / dsl_total)
    direction = "higher" if difference > 0 else "lower"
    if difference:
        print(f"Fiber customers' churn rate was {abs(difference):.1f} percentage points")
        print(f"{direction} than DSL customers' rate.")
    else:
        print("Fiber and DSL customers had the same churn rate.")
    print("The data records service type and cannot tell us whether changing")
    print("a customer's internet speed would change their likelihood of leaving.")


if __name__ == "__main__":
    main()
