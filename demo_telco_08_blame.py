"""Rank individual churn predictors and compare churn by internet service."""
import csv
import math
import random
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        # Customer IDs identify records and are unsuitable for predicting new ones.
        fields = [
            name for name in reader.fieldnames
            if name not in {"customerID", "churn"} and not name.endswith("X")
        ]
        customers = []
        for row in reader:
            outcome = row["churn"].strip()
            if outcome == "?":
                continue
            values = {}
            for name in fields:
                value = row[name].strip()
                if value in {"", "?"}:
                    values[name] = None
                elif name[0].isupper():
                    values[name] = float(value)
                else:
                    values[name] = value
            customers.append((values, {"Yes": 1, "No": 0}[outcome]))
    return fields, customers


def log_loss(probability, left):
    return -math.log(probability if left else 1 - probability)


def prediction_gains(fields, customers):
    """Measure held-out log-loss improvement over the overall churn rate."""
    shuffled = customers.copy()
    random.Random(42).shuffle(shuffled)
    gains = dict.fromkeys(fields, 0.0)
    for fold in range(5):
        test = shuffled[fold::5]
        train = [row for index, row in enumerate(shuffled) if index % 5 != fold]
        baseline = sum(left for _, left in train) / len(train)
        for field in fields:
            cuts = []
            if field[0].isupper():
                observed = sorted(
                    values[field] for values, _ in train if values[field] is not None
                )
                cuts = sorted({
                    observed[len(observed) * fifth // 5] for fifth in range(1, 5)
                }) if observed else []

            def group(values):
                value = values[field]
                return bisect_right(cuts, value) if cuts and value is not None else value

            totals = Counter(group(values) for values, _ in train)
            departures = Counter(group(values) for values, left in train if left)
            for values, left in test:
                key = group(values)
                # Shrink small groups toward the training churn rate.
                probability = (departures[key] + 10 * baseline) / (totals[key] + 10)
                gains[field] += log_loss(baseline, left) - log_loss(probability, left)
    return gains


def churn_counts(customers, field):
    counts = defaultdict(Counter)
    for values, left in customers:
        value = values[field]
        if value is not None:
            counts[value][left] += 1
    return counts


def print_rates(counts, labels):
    for value, label in labels:
        outcomes = counts[value]
        total = outcomes.total()
        if total:
            print(f"  {label}: {outcomes[1] / total:.1%} ({outcomes[1]:,} of {total:,})")


def main():
    fields, customers = read_customers()
    gains = prediction_gains(fields, customers)
    best = max(gains, key=gains.get)
    label = "Contract type" if best == "contract" else best.rstrip("+-")
    print(f"Which single customer fact tells us the most? {label}.")
    print("It gave the most accurate churn probabilities on held-out customers")
    print("when each customer fact was tested on its own.")
    if best == "contract":
        print_rates(churn_counts(customers, best), [
            ("Month_to_month", "Month-to-month"),
            ("One_year", "One-year contract"),
            ("Two_year", "Two-year contract"),
        ])

    print("\nDoes faster internet reduce churn?")
    services = churn_counts(customers, "internetService")
    print_rates(services, [
        ("Fiber_optic", "Fiber optic"),
        ("DSL", "DSL"),
        ("No", "No internet"),
    ])
    fiber, dsl = services["Fiber_optic"], services["DSL"]
    gap = fiber[1] / fiber.total() - dsl[1] / dsl.total()
    direction = "higher" if gap >= 0 else "lower"
    print(f"Fiber churn was {abs(gap):.1%}".replace("%", " percentage points")
          + f" {direction} than DSL churn.")
    print("The data records service type. Actual speeds were unmeasured, and")
    print("the comparison cannot tell us whether a speed upgrade changes churn.")


if __name__ == "__main__":
    main()
