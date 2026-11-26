"""Rank individual churn predictors and compare observed internet churn rates."""

import csv
from bisect import bisect_left
from collections import Counter, defaultdict
from math import log2
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MISSING = {"", "?"}


def churn_counts(rows, column):
    groups = defaultdict(Counter)
    for row in rows:
        groups[row[column]][row["churn"]] += 1
    return groups


def entropy(counts):
    total = sum(counts.values())
    return -sum((count / total) * log2(count / total) for count in counts.values() if count)


def information_gain(rows, column):
    """Measure the average reduction in uncertainty after learning a feature."""
    if column[0].isupper():
        # Use five roughly equal-sized groups for continuous values. Keep ties together.
        values = sorted(float(row[column]) for row in rows if row[column] not in MISSING)
        cuts = sorted({values[len(values) * i // 5] for i in range(1, 5)}) if len(set(values)) > 5 else []
        groups = defaultdict(Counter)
        for row in rows:
            value = row[column]
            if value in MISSING:
                group = None
            elif cuts:
                group = bisect_left(cuts, float(value))
            else:
                group = float(value)
            groups[group][row["churn"]] += 1
    else:
        groups = churn_counts(rows, column)

    remaining = sum(
        sum(counts.values()) * entropy(counts) for counts in groups.values()
    ) / len(rows)
    return entropy(Counter(row["churn"] for row in rows)) - remaining


def describe_rates(groups):
    for value, counts in groups.items():
        left = counts["Yes"]
        total = sum(counts.values())
        print(f"  {value.replace('_', ' ')}: {left / total:.1%} left ({left:,} of {total:,})")


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        predictors = [
            column for column in reader.fieldnames
            if column not in {"customerID", "churn"} and not column.endswith("X")
        ]
        rows = [
            {column: row[column].strip() for column in reader.fieldnames}
            for row in reader
            if row["churn"].strip() in {"Yes", "No"}
        ]

    best = max(predictors, key=lambda column: information_gain(rows, column))
    name = {"contract": "Contract type"}.get(best, best.rstrip("+-"))
    print(f"1. Which single fact tells us the most about who leaves?")
    print(f"{name} was the strongest single predictor among {len(rows):,} customers.")
    describe_rates(churn_counts(rows, best))
    print("The ranking measures how much knowing each fact reduces uncertainty about who left.")

    internet = churn_counts(rows, "internetService")
    print("\n2. Does faster internet reduce churn?")
    describe_rates(internet)
    fiber_rate = internet["Fiber_optic"]["Yes"] / sum(internet["Fiber_optic"].values())
    dsl_rate = internet["DSL"]["Yes"] / sum(internet["DSL"].values())
    difference = 100 * (fiber_rate - dsl_rate)
    if difference:
        direction = "higher" if difference > 0 else "lower"
        print(f"Fiber customers had a {abs(difference):.1f} percentage point {direction} churn rate than DSL customers.")
    else:
        print("Fiber and DSL customers had the same observed churn rate.")
    print("These records show service type, not measured speeds. The comparison cannot tell us")
    print("whether upgrading a customer to fiber would change their likelihood of leaving.")


if __name__ == "__main__":
    main()
