"""Answer two customer churn questions using the MOOT telecom data."""

import csv
from collections import defaultdict
from math import fsum
from pathlib import Path
from random import Random
from statistics import quantiles
from bisect import bisect_right

DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
FOLD_COUNT = 5


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        features = [
            name for name in reader.fieldnames
            if name not in {"customerID", "churn"} and name[-1] not in "+-X"
        ]
        customers = []
        for row in reader:
            if row["churn"].strip() not in {"Yes", "No"}:
                continue
            facts = {}
            for name in features:
                value = row[name].strip()
                if value in {"", "?"}:
                    facts[name] = None
                else:
                    facts[name] = float(value) if name[0].isupper() else value
            customers.append((facts, row["churn"].strip() == "Yes"))
    return features, customers


def churn_groups(customers, group_for):
    groups = defaultdict(lambda: [0, 0])
    for facts, left in customers:
        counts = groups[group_for(facts)]
        counts[0] += left
        counts[1] += 1
    return groups


def prediction_errors(features, customers):
    """Compare one-fact churn probabilities on customers held out of training."""
    shuffled = customers.copy()
    Random(42).shuffle(shuffled)
    errors = dict.fromkeys(features, 0.0)
    baseline_error = 0.0
    for fold in range(FOLD_COUNT):
        training = [row for i, row in enumerate(shuffled) if i % FOLD_COUNT != fold]
        testing = shuffled[fold::FOLD_COUNT]
        baseline = sum(left for _, left in training) / len(training)
        baseline_error += fsum((left - baseline) ** 2 for _, left in testing)

        for name in features:
            cuts = []
            if name[0].isupper():
                values = [facts[name] for facts, _ in training if facts[name] is not None]
                if len(set(values)) > 10:
                    cuts = sorted(set(quantiles(values, n=10)))

            def group(facts):
                value = facts[name]
                return bisect_right(cuts, value) if cuts and value is not None else value

            counts = churn_groups(training, group)
            rates = {value: left / total for value, (left, total) in counts.items()}
            errors[name] += fsum(
                (left - rates.get(group(facts), baseline)) ** 2
                for facts, left in testing
            )
    return baseline_error, errors


def print_internet_comparison(customers):
    print("\n2. Does faster internet reduce churn?")
    print("Using service type as a proxy for speed, here is how often customers left:")
    counts = churn_groups(customers, lambda facts: facts["internetService"])
    for service, label in (("Fiber_optic", "Fiber"), ("DSL", "DSL"), ("No", "No internet")):
        if service in counts:
            left, total = counts[service]
            print(f"  {label}: {left / total:.1%} ({left:,} of {total:,})")

    fiber_left, fiber_total = counts["Fiber_optic"]
    dsl_left, dsl_total = counts["DSL"]
    gap = 100 * (fiber_left / fiber_total - dsl_left / dsl_total)
    if gap:
        direction = "higher" if gap > 0 else "lower"
        print(f"Fiber customers had a {abs(gap):.1f} percentage point {direction} churn rate than DSL customers.")
    else:
        print("Fiber and DSL customers had the same churn rate.")
    print("These records show an association. They cannot tell us whether switching")
    print("a customer to fiber would change their chance of leaving.")


def main():
    features, customers = load_customers()
    baseline, errors = prediction_errors(features, customers)
    best = min(errors, key=errors.get)
    labels = {"contract": "Contract type", "tenure": "Time with the company"}
    print("1. Which single customer fact best predicts churn?")
    print(f"{labels.get(best, best)} was the strongest single predictor.")
    print(f"It reduced squared prediction error by {1 - errors[best] / baseline:.1%}")
    print("compared with using the overall churn rate, on customers held out of training.")
    print("The comparison used customer attributes, excluding IDs and MOOT goal columns.")
    if best == "contract":
        for contract, (left, total) in sorted(churn_groups(customers, lambda facts: facts[best]).items()):
            print(f"  {contract.replace('_', ' ').capitalize()}: {left / total:.1%} ({left:,} of {total:,})")
    print_internet_comparison(customers)


if __name__ == "__main__":
    main()
