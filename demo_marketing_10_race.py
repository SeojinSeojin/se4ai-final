"""Compare three contact lists on a held-out grocery campaign."""
import csv
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, pstdev


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
SPEND = "MNTTOTAL"
ACCEPTS = "ACCEPTEDCMPOVERALL"
TENURE = "CUSTOMER_DAYS+"
FEATURES = (
    "INCOME", "RECENCY", SPEND, ACCEPTS, TENURE,
    "MNTWINES", "MNTMEATPRODUCTS", "NUMDEALSPURCHASES+",
    "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+",
    "NUMWEBVISITSMONTH+", "ACCEPTEDCMP1", "ACCEPTEDCMP2",
    "ACCEPTEDCMP3", "ACCEPTEDCMP4", "ACCEPTEDCMP5",
    "KIDHOME", "TEENHOME",
)
LOG_FEATURES = {"INCOME", SPEND, "MNTWINES", "MNTMEATPRODUCTS"}
CONTACT_FRACTION = 0.10


def read_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        headers = next(reader)
        columns = [
            (i, name) for i, name in enumerate(headers) if not name.endswith("X")
        ]
        seen = set()
        for cells in reader:
            if not cells:
                continue
            values = tuple(cells[i].strip() for i, _ in columns)
            if values in seen:
                continue
            seen.add(values)
            row = {
                name: None if value == "?" else
                float(value) if name[0].isupper() else value
                for (_, name), value in zip(columns, values)
            }
            if row[RESPONSE] is not None:
                yield row


def split_customers(customers):
    # Keep identical model inputs together even if their recorded outcomes differ.
    groups = defaultdict(list)
    for row in customers:
        groups[tuple(row[name] for name in FEATURES)].append(row)
    blocks = list(groups.values())
    random.Random(42).shuffle(blocks)
    cut = round(0.60 * len(blocks))
    return (
        [row for block in blocks[:cut] for row in block],
        [row for block in blocks[cut:] for row in block],
    )


def fit_score(training):
    def raw(row, name):
        value = row[name]
        if value is not None and name in LOG_FEATURES:
            return math.log1p(value)
        return value

    scales = []
    for name in FEATURES:
        observed = [value for row in training if (value := raw(row, name)) is not None]
        scales.append(
            (median(observed), mean(observed), pstdev(observed) or 1.0)
            if observed else (0.0, 0.0, 1.0)
        )

    def vector(row):
        features = [1.0]
        for name, (fill, center, scale) in zip(FEATURES, scales):
            value = raw(row, name)
            features.append(max(-6.0, min(6.0, ((fill if value is None else value) - center) / scale)))
        return features

    examples = [(vector(row), row[RESPONSE]) for row in training]
    weights = [0.0] * (len(FEATURES) + 1)

    def log_odds(features):
        return sum(weight * value for weight, value in zip(weights, features))

    # Batch gradient descent for logistic regression with L2 regularization.
    for _ in range(300):
        gradient = [0.0] * len(weights)
        for features, outcome in examples:
            score = max(-35.0, min(35.0, log_odds(features)))
            error = 1.0 / (1.0 + math.exp(-score)) - outcome
            for i, value in enumerate(features):
                gradient[i] += error * value
        for i, change in enumerate(gradient):
            penalty = 0.02 * weights[i] if i else 0.0
            weights[i] -= 0.25 * (change / len(examples) + penalty)

    return lambda row: log_odds(vector(row))


def percentiles(rows, name):
    values = sorted(row[name] for row in rows if row[name] is not None)
    scores = {None: 0.0}
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[end] == values[start]:
            end += 1
        scores[values[start]] = (start + end + 1) / (2 * len(values))
        start = end
    return scores


def average(rows, name):
    values = [row[name] for row in rows if row[name] is not None]
    return f"{mean(values):,.0f}" if values else "unavailable"


def main():
    training, test = split_customers(read_customers())
    budget = max(1, round(CONTACT_FRACTION * len(test)))
    model = fit_score(training)
    spend_ranks = percentiles(test, SPEND)
    accept_ranks = percentiles(test, ACCEPTS)
    rules = {
        "Highest income": lambda row: (
            row["INCOME"] if row["INCOME"] is not None else -math.inf
        ),
        "Past spend and campaign yeses": lambda row: (
            spend_ranks[row[SPEND]] + accept_ranks[row[ACCEPTS]]
        ),
        "Predicted campaign response": model,
    }
    results = {}
    print(f"Campaign test: {len(training):,} records to learn from, {len(test):,} held out.")
    print(f"Assumed budget: {budget} contacts for each list (about {CONTACT_FRACTION:.0%}).")
    print("The current rule gives equal weight to ranks for past spend and past yeses.")
    print()
    print(f"{'Contact list':34} {'Responded':>14} {'Past spend*':>13} {'Tenure*':>12}")
    for label, score in rules.items():
        selected = sorted(test, key=score, reverse=True)[:budget]
        yes = sum(row[RESPONSE] == 1 for row in selected)
        results[label] = yes
        responded = f"{yes}/{budget} ({yes / budget:.1%})"
        print(f"{label:34} {responded:>14} {average(selected, SPEND):>13}"
              f" {average(selected, TENURE):>10} d")

    print()
    predicted = results["Predicted campaign response"]
    for question, baseline in (
        ("Better than contacting the richest customers?", "Highest income"),
        ("More responders than your current list?", "Past spend and campaign yeses"),
    ):
        other = results[baseline]
        difference = predicted - other
        if difference > 0:
            answer = f"Yes, by {difference} responders"
        elif difference < 0:
            answer = f"No, it found {-difference} fewer responders"
        else:
            answer = "No, both lists found the same number of responders"
        print(f"{question} {answer} in this test ({predicted} vs. {other}).")

    print()
    print("*Past spend and customer tenure are averages of recorded history.")
    print("The file tracks campaign response and past behavior. A future campaign")
    print("would need to measure new sales, retention, and the effect of contacting people.")


if __name__ == "__main__":
    main()
