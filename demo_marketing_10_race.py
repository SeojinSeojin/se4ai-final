"""Compare three ways to allocate the same contact budget."""
import csv
import math
import random
from bisect import bisect_right
from pathlib import Path
from statistics import mean, median, pstdev


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
OUTCOME = "RESPONSE+"
FOLDS = 5
CONTACT_SHARE = 0.20
FEATURES = (
    "INCOME", "RECENCY", "CUSTOMER_DAYS+", "KIDHOME", "TEENHOME",
    "MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS", "MNTFISHPRODUCTS",
    "MNTSWEETPRODUCTS", "MNTGOLDPRODS", "NUMDEALSPURCHASES+",
    "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+",
    "NUMWEBVISITSMONTH+", "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3",
    "ACCEPTEDCMP4", "ACCEPTEDCMP5", "COMPLAIN-",
)


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        numeric = [name for name in reader.fieldnames
                   if name[0].isupper() and not name.endswith("X")]
        return [
            {name: None if row[name].strip() in {"?", ""} else float(row[name])
             for name in numeric}
            for row in reader
            if row[OUTCOME].strip() in {"0", "1"}
        ]


def transform(value):
    return math.copysign(math.log1p(abs(value)), value)


def design(train, test):
    columns = []
    for name in FEATURES:
        observed = [transform(row[name]) for row in train if row[name] is not None]
        if not observed:
            continue
        columns.append((name, median(observed), mean(observed), pstdev(observed) or 1.0))

    def encode(row):
        return [1.0] + [
            ((fill if row[name] is None else transform(row[name])) - center) / scale
            for name, fill, center, scale in columns
        ]

    return [encode(row) for row in train], [encode(row) for row in test]


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def fit_logistic(inputs, outcomes):
    weights = [0.0] * len(inputs[0])
    for _ in range(250):
        gradient = [0.0] * len(weights)
        for values, outcome in zip(inputs, outcomes):
            score = max(-40.0, min(40.0, dot(weights, values)))
            error = 1.0 / (1.0 + math.exp(-score)) - outcome
            for index, value in enumerate(values):
                gradient[index] += error * value
        for index, total in enumerate(gradient):
            penalty = 0.02 * weights[index] if index else 0.0
            weights[index] -= 0.2 * (total / len(inputs) + penalty)
    return weights


def rank_value(row, field):
    value = row[field]
    return -math.inf if value is None else value


def current_scores(rows):
    spend = [rank_value(row, "MNTTOTAL") for row in rows]
    accepts = [rank_value(row, "ACCEPTEDCMPOVERALL") for row in rows]
    spend_order = sorted(spend)
    accepts_order = sorted(accepts)
    return [
        bisect_right(spend_order, amount) + bisect_right(accepts_order, count)
        for amount, count in zip(spend, accepts)
    ]


def race(customers):
    rng = random.Random(42)
    folds = [[] for _ in range(FOLDS)]
    for outcome in (0, 1):
        group = [row for row in customers if row[OUTCOME] == outcome]
        rng.shuffle(group)
        for index, row in enumerate(group):
            folds[index % FOLDS].append(row)

    responders = [0, 0, 0]
    contacts = 0
    for index, test in enumerate(folds):
        rng.shuffle(test)  # Resolve tied scores independently of response.
        train = [row for other, fold in enumerate(folds) if other != index for row in fold]
        train_inputs, test_inputs = design(train, test)
        weights = fit_logistic(train_inputs, [row[OUTCOME] for row in train])
        rankings = (
            [rank_value(row, "INCOME") for row in test],
            current_scores(test),
            [dot(weights, values) for values in test_inputs],
        )
        budget = round(len(test) * CONTACT_SHARE)
        contacts += budget
        for strategy, scores in enumerate(rankings):
            selected = sorted(range(len(test)), key=scores.__getitem__, reverse=True)[:budget]
            responders[strategy] += sum(int(test[i][OUTCOME]) for i in selected)
    return contacts, responders


def answer(question, baseline, model, contacts):
    difference = model - baseline
    if difference == 0:
        print(f"{question} They tied at {model} responders.")
        return
    verdict = "Yes" if difference > 0 else "No"
    comparison = "more" if difference > 0 else "fewer"
    print(f"{question} {verdict}. The response score found {abs(difference)} {comparison} "
          f"responders ({100 * abs(difference) / contacts:.1f} percentage points).")


def main():
    customers = read_customers()
    contacts, (richest, current, model) = race(customers)
    print(f"We tested the three contact lists on {len(customers):,} customer records, "
          f"with the same budget of {contacts:,} contacts each (about {CONTACT_SHARE:.0%}).")
    print("For your current rule, we gave equal weight to rank by past spending and "
          "rank by the number of past campaigns accepted.")
    print("The response score uses shopping and campaign history, income and other "
          "customer details. Each customer's score was learned from other customers.")
    print()
    for label, count in (
        ("Richest customers", richest),
        ("Past spending and campaign acceptances", current),
        ("Response score", model),
    ):
        print(f"{label:40} {count:3} responders out of {contacts} ({count / contacts:.1%})")
    print()
    answer("Is the score better than contacting the richest?", richest, model, contacts)
    answer("Does it find more responders than your current rule?", current, model, contacts)
    print()
    print("These results measure who said yes to the recorded campaign. "
          "They do not measure future purchases, retention, or how many extra sales "
          "a mailing or phone call would cause.")


if __name__ == "__main__":
    main()
