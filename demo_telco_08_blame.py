"""Find the strongest single churn signal and compare fiber with DSL."""

from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from statistics import mean, quantiles

import ezr
from demo_telco_01_remember import label, tenure_band
from demo_telco_03_remember import print_rates


def churn_by(rows, churn, group):
    counts = defaultdict(Counter)
    for row in rows:
        counts[group(row)][row[churn]] += 1
    return counts


def rate(counts):
    return counts["Yes"] / sum(counts.values())


def strongest_signal(rows, columns):
    churn = columns["churn"]
    shuffled = rows[:]
    Random(42).shuffle(shuffled)
    split = len(shuffled) * 4 // 5
    train, test = shuffled[:split], shuffled[split:]
    baseline = mean(row[churn] == "Yes" for row in train)
    scores = {}
    for name, index in columns.items():
        if name in {"customerID", "churn"} or name.endswith("X"):
            continue
        values = [row[index] for row in train if row[index] != "?"]
        # The file spells its numeric tenure field with a lowercase initial.
        numeric = name == "tenure" or isinstance(ezr.Col(name), ezr.Num)
        cuts = quantiles(values, n=4, method="inclusive") if numeric and len(set(values)) > 2 else []

        def group(row):
            value = row[index]
            return bisect_left(cuts, value) if cuts and value != "?" else value

        rates = {key: rate(counts) for key, counts in churn_by(train, churn, group).items()}
        scores[name] = mean((rates.get(group(row), baseline) - (row[churn] == "Yes")) ** 2
                            for row in test)

    winner = min(scores, key=scores.get)
    field = "Contract type" if winner == "contract" else winner
    print("Which single customer fact tells us the most about who leaves?")
    print(f"{field} gave the most accurate churn estimates on a held-out fifth "
          "of customers. Each estimate used just one customer fact.")
    if winner == "contract":
        counts = churn_by(rows, churn, lambda row: row[columns[winner]])
        print_rates((label(term).capitalize(), counts[term])
                    for term in sorted(counts, key=lambda term: rate(counts[term]), reverse=True))


def internet_comparison(rows, columns):
    internet, churn, contract, tenure = (
        columns[name] for name in ("internetService", "churn", "contract", "tenure")
    )
    print("\nDoes faster internet service reduce churn?")
    observed = churn_by(rows, churn, lambda row: row[internet])
    print_rates((title, observed[service]) for service, title in
                (("Fiber_optic", "Fiber"), ("DSL", "DSL"), ("No", "No internet service")))

    # Compare both services using the same mix of contract and tenure groups.
    services = ("Fiber_optic", "DSL")
    groups = defaultdict(list)
    for row in rows:
        if row[internet] in services and "?" not in (row[contract], row[tenure]):
            groups[row[contract], tenure_band(row[tenure])].append(row)

    weighted = Counter()
    total = 0
    for group in groups.values():
        counts = churn_by(group, churn, lambda row: row[internet])
        if all(counts[service] for service in services):
            total += len(group)
            for service in services:
                weighted[service] += len(group) * rate(counts[service])
    if total:
        fiber, dsl = (weighted[service] / total for service in services)
        print(f"Using the same mix of contract types and time as a customer "
              f"({total:,} customers), churn was {fiber:.1%} for fiber vs. {dsl:.1%} for DSL.")
    print("Fiber customers left more often in these records. The file records service "
          "type. Whether upgrading a customer to faster internet would change their "
          "chance of leaving remains unknown.")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    columns = {name: index for index, name in enumerate(next(source))}
    rows = [row for row in source if row[columns["churn"]] in ("Yes", "No")]
    strongest_signal(rows, columns)
    internet_comparison(rows, columns)


if __name__ == "__main__":
    main()
