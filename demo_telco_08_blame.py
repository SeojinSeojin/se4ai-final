"""Rank customer facts by information gain and compare observed churn rates."""

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import quantiles


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MISSING = {"", "?"}


def entropy(counts):
    total = sum(counts)
    return -sum((count / total) * math.log2(count / total) for count in counts if count)


def feature_values(rows, field):
    values = [row[field].strip() for row in rows]
    # Group tenure into practical ranges even though the header marks it symbolic.
    if field == "tenure":
        return [
            None if value in MISSING else sum(int(value) >= cut for cut in (6, 12, 24, 48))
            for value in values
        ]
    if field[0].isupper():
        numbers = [None if value in MISSING else float(value) for value in values]
        observed = [number for number in numbers if number is not None]
        cuts = sorted(set(quantiles(observed, n=4))) if len(set(observed)) > 4 else []
        return [
            sum(number > cut for cut in cuts) if number is not None and cuts else number
            for number in numbers
        ]
    return [None if value in MISSING else value for value in values]


def information_gain(rows, field):
    groups = defaultdict(Counter)
    for value, row in zip(feature_values(rows, field), rows):
        if value is not None:
            groups[value][row["churn"].strip()] += 1
    totals = Counter()
    for counts in groups.values():
        totals.update(counts)
    known = sum(totals.values())
    if not known:
        return 0.0
    remaining = sum(sum(counts.values()) * entropy(counts.values()) for counts in groups.values())
    return (known * entropy(totals.values()) - remaining) / len(rows)


def churn_counts(rows, field):
    groups = defaultdict(Counter)
    for row in rows:
        value = row[field].strip()
        if value not in MISSING:
            groups[value][row["churn"].strip()] += 1
    return groups


def print_rates(groups, labels):
    for value, label in labels.items():
        counts = groups[value]
        total = sum(counts.values())
        if total:
            print(f"  {label}: {counts['Yes'] / total:.1%} ({counts['Yes']:,} of {total:,})")


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        fields = [
            field for field in reader.fieldnames
            if field not in {"customerID", "churn"} and not field.endswith(("+", "-", "X"))
        ]
        rows = [row for row in reader if row["churn"].strip() in {"Yes", "No"}]

    best = max(fields, key=lambda field: information_gain(rows, field))
    labels = {"contract": "contract term"}
    print(f"1. The strongest single clue about churn is {labels.get(best, best)}.")
    print("   It reduced uncertainty about who left more than any other customer fact tested.")
    contract_labels = {
        "Month_to_month": "Month-to-month",
        "One_year": "One-year contract",
        "Two_year": "Two-year contract",
    }
    groups = churn_counts(rows, best)
    print_rates(groups, contract_labels if best == "contract" else {value: value for value in groups})

    print()
    services = churn_counts(rows, "internetService")
    fiber, dsl = services["Fiber_optic"], services["DSL"]
    gap = fiber["Yes"] / sum(fiber.values()) - dsl["Yes"] / sum(dsl.values())
    comparison = "higher" if gap > 0 else "lower"
    print("2. Does faster internet reduce churn?")
    print_rates(services, {"Fiber_optic": "Fiber", "DSL": "DSL", "No": "No internet service"})
    if gap:
        print(f"   Fiber customers left at a rate {abs(gap) * 100:.1f} percentage points {comparison} than DSL customers.")
    else:
        print("   Fiber and DSL customers left at the same rate.")
    print("   These records compare service types. They cannot tell us what would happen")
    print("   if the same customers were given faster internet.")


if __name__ == "__main__":
    main()
