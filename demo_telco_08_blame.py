"""Rank single customer facts and compare churn by internet service."""

import csv
import math
import random
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MISSING = {"", "?"}
LABELS = {
    "contract": "contract term",
    "tenure": "time with the company (in months)",
    "internetService": "internet service type",
    "MonthlyCharges-": "monthly charges",
    "TotalCharges-": "total charges",
}


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        facts = [
            name for name in reader.fieldnames
            if name not in {"customerID", "churn"} and not name.endswith("X")
        ]
        customers = [row for row in reader if row["churn"] in {"Yes", "No"}]
    return facts, customers


def numeric_cuts(training, fact):
    values = sorted(float(row[fact]) for row in training if row[fact].strip() not in MISSING)
    return sorted({
        values[len(values) * tenth // 10]
        for tenth in range(1, 10)
    }) if values else []


def group(value, cuts):
    value = value.strip()
    if value in MISSING:
        return None
    return value if cuts is None else bisect_right(cuts, float(value))


def log_loss(probability, churned):
    return -math.log(probability if churned else 1 - probability)


def rank_facts(facts, customers):
    shuffled = customers.copy()
    random.Random(42).shuffle(shuffled)
    losses = dict.fromkeys(facts, 0.0)
    baseline_loss = 0.0
    folds = 5
    prior_weight = 10

    for fold in range(folds):
        training = [row for i, row in enumerate(shuffled) if i % folds != fold]
        testing = shuffled[fold::folds]
        baseline = sum(row["churn"] == "Yes" for row in training) / len(training)
        baseline_loss += sum(log_loss(baseline, row["churn"] == "Yes") for row in testing)

        for fact in facts:
            cuts = numeric_cuts(training, fact) if fact[0].isupper() else None
            totals = Counter()
            departures = Counter()
            for row in training:
                key = group(row[fact], cuts)
                totals[key] += 1
                departures[key] += row["churn"] == "Yes"
            for row in testing:
                key = group(row[fact], cuts)
                estimate = (departures[key] + prior_weight * baseline) / (totals[key] + prior_weight)
                losses[fact] += log_loss(estimate, row["churn"] == "Yes")

    return sorted(((fact, 1 - loss / baseline_loss) for fact, loss in losses.items()),
                  key=lambda result: result[1], reverse=True)


def print_rates(customers, fact):
    groups = defaultdict(list)
    for row in customers:
        groups[row[fact]].append(row["churn"] == "Yes")
    for value, outcomes in sorted(groups.items(), key=lambda item: -sum(item[1]) / len(item[1])):
        label = {"No": "No internet service", "Fiber_optic": "Fiber optic"}.get(
            value, value.replace("_", " ")
        ) if fact == "internetService" else value.replace("_", " ")
        print(f"  {label}: {sum(outcomes) / len(outcomes):.1%} churn "
              f"({sum(outcomes):,} of {len(outcomes):,} customers)")


def main():
    facts, customers = load_customers()
    winner, improvement = rank_facts(facts, customers)[0]
    print("Which customer fact best predicts churn?")
    print(f"  {LABELS.get(winner, winner).capitalize()} was the strongest single predictor "
          f"among {len(facts)} customer facts.")
    print(f"  It reduced prediction error by {improvement:.1%} compared with giving everyone")
    print("  the same churn estimate, when tested on customers held out of training.")
    print_rates(customers, winner)

    print("\nDoes faster internet reduce churn?")
    print_rates(customers, "internetService")
    rates = {}
    for service in ("Fiber_optic", "DSL"):
        outcomes = [row["churn"] == "Yes" for row in customers if row["internetService"] == service]
        rates[service] = sum(outcomes) / len(outcomes)
    gap = 100 * (rates["Fiber_optic"] - rates["DSL"])
    direction = "higher" if gap >= 0 else "lower"
    print(f"  Fiber customers had {abs(gap):.1f} percentage points {direction} churn than DSL customers.")
    print("  Service type is a proxy for speed. These records do not establish whether")
    print("  upgrading a customer to faster service would change their chance of leaving.")


if __name__ == "__main__":
    main()
