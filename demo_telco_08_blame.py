"""Rank single customer facts and compare churn by internet service."""

from bisect import bisect_right
from collections import defaultdict
import csv
from math import log
from pathlib import Path
from random import Random


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
FOLDS = 5
NUMERIC_BINS = 10
MISSING = object()
LABELS = {
    "Month_to_month": "Month-to-month",
    "One_year": "One-year",
    "Two_year": "Two-year",
    "Fiber_optic": "Fiber optic",
    "DSL": "DSL",
    "No": "No internet service",
}


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        features = [
            name for name in reader.fieldnames
            if name not in {"churn", "customerID"} and not name.endswith("X")
        ]
        customers = []
        for row in reader:
            if row["churn"].strip() not in {"Yes", "No"}:
                continue
            facts = {}
            for name in features:
                value = row[name].strip()
                if value in {"", "?"}:
                    facts[name] = MISSING
                elif name[0].isupper():
                    facts[name] = float(value)
                else:
                    facts[name] = value
            customers.append((facts, row["churn"].strip() == "Yes"))
    return features, customers


def score_features(features, customers):
    """Measure improvement over the overall churn rate on held-out customers."""
    folds = [[] for _ in range(FOLDS)]
    rng = Random(42)
    for outcome in (False, True):
        group = [customer for customer in customers if customer[1] == outcome]
        rng.shuffle(group)
        for index, customer in enumerate(group):
            folds[index % FOLDS].append(customer)

    gains = dict.fromkeys(features, 0.0)
    for index, test in enumerate(folds):
        train = [customer for i, fold in enumerate(folds) if i != index for customer in fold]
        baseline = sum(churned for _, churned in train) / len(train)
        for name in features:
            cuts = []
            if name[0].isupper():
                values = sorted(facts[name] for facts, _ in train if facts[name] is not MISSING)
                if values:
                    cuts = sorted({
                        values[len(values) * part // NUMERIC_BINS]
                        for part in range(1, NUMERIC_BINS)
                    })

            def bucket(value):
                return bisect_right(cuts, value) if cuts and value is not MISSING else value

            counts = defaultdict(lambda: [0, 0])
            for facts, churned in train:
                counts[bucket(facts[name])][churned] += 1
            for facts, churned in test:
                stayed, left = counts.get(bucket(facts[name]), (0, 0))
                # A small prior stabilizes rare groups and handles unseen values.
                probability = (left + 2 * baseline) / (stayed + left + 2)
                actual, reference = (
                    (probability, baseline) if churned else (1 - probability, 1 - baseline)
                )
                gains[name] += log(actual / reference)
    return sorted(features, key=gains.get, reverse=True)


def churn_counts(customers, feature, value):
    outcomes = [churned for facts, churned in customers if facts[feature] == value]
    return sum(outcomes), len(outcomes)


def show_rate(left, total):
    return f"{left / total:.1%} ({left:,} of {total:,})" if total else "no customers"


def main():
    features, customers = load_customers()
    best = score_features(features, customers)[0]
    best_label = "Contract type" if best == "contract" else best
    print("1. Which single customer fact best predicts churn?")
    print(f"{best_label} gave the most accurate churn probabilities on held-out customers.")
    print("Each fact was tested on its own against the overall churn rate.")
    if best == "contract":
        for contract in ("Month_to_month", "One_year", "Two_year"):
            print(f"  {LABELS[contract]}: {show_rate(*churn_counts(customers, best, contract))} left")

    print("\n2. Does faster internet service reduce churn?")
    fiber_left, fiber_total = churn_counts(customers, "internetService", "Fiber_optic")
    dsl_left, dsl_total = churn_counts(customers, "internetService", "DSL")
    gap = 100 * (fiber_left / fiber_total - dsl_left / dsl_total)
    print(f"Fiber customers left {abs(gap):.1f} percentage points "
          f"{'more' if gap >= 0 else 'less'} often than DSL customers in this data.")
    for service in ("Fiber_optic", "DSL", "No"):
        print(f"  {LABELS[service]}: {show_rate(*churn_counts(customers, 'internetService', service))} left")

    print("Churn by contract type:")
    for contract in ("Month_to_month", "One_year", "Two_year"):
        group = [customer for customer in customers if customer[0]["contract"] == contract]
        fiber = show_rate(*churn_counts(group, "internetService", "Fiber_optic"))
        dsl = show_rate(*churn_counts(group, "internetService", "DSL"))
        print(f"  {LABELS[contract]}: fiber {fiber}, DSL {dsl}")
    print("The CSV records service type. It has no measured speeds or evidence of what would "
          "happen if the same customer switched services.")


if __name__ == "__main__":
    main()
