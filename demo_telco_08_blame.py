"""Summarize customer churn using the bundled MOOT CSV."""

import csv
import math
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MISSING = {"", "?"}
LABELS = {
    "contract": "contract term",
    "Month_to_month": "Month-to-month",
    "One_year": "One-year",
    "Two_year": "Two-year",
    "Fiber_optic": "Fiber optic",
    "No": "No internet service",
}


def group_outcomes(rows, column):
    """Count churn outcomes by category or numeric quartile band."""
    pairs = [(row[column], row["churn"]) for row in rows if row[column] not in MISSING]
    if column[0].isupper() and pairs:
        values = sorted(float(value) for value, _ in pairs)
        cuts = sorted({values[(len(values) - 1) * q // 4] for q in (1, 2, 3)})
        pairs = [(bisect_left(cuts, float(value)), outcome) for value, outcome in pairs]

    groups = defaultdict(Counter)
    for value, outcome in pairs:
        groups[value][outcome] += 1
    return groups


def information_gain(groups):
    """Measure the average reduction in uncertainty about churn, in bits."""
    outcomes = Counter()
    for counts in groups.values():
        outcomes.update(counts)
    total = outcomes.total()
    return sum(
        count / total * math.log2(count * total / (counts.total() * outcomes[outcome]))
        for counts in groups.values()
        for outcome, count in counts.items()
    )


def show_rates(groups):
    for value, counts in sorted(groups.items()):
        total = counts.total()
        left = counts["Yes"]
        label = LABELS.get(value, str(value).replace("_", " "))
        print(f"  {label}: {left / total:.1%} left ({left:,} of {total:,})")


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        # Exclude the identifier, churn outcome, and MOOT goals and ignored columns.
        columns = [
            name for name in reader.fieldnames
            if name not in {"customerID", "churn"} and not name.endswith(("+", "-", "X"))
        ]
        rows = [
            {name: value.strip() for name, value in row.items()}
            for row in reader
            if row["churn"].strip() in {"Yes", "No"}
        ]

    grouped = {column: group_outcomes(rows, column) for column in columns}
    best = max(columns, key=lambda column: information_gain(grouped[column]))

    print(f"1. Which customer fact tells us the most about churn? {LABELS.get(best, best).capitalize()}.")
    show_rates(grouped[best])
    print(
        "   We compared one customer field at a time and ranked them by how much\n"
        "   they reduced uncertainty about who left. Numeric fields were grouped\n"
        "   into quartile bands, and missing values were skipped."
    )

    internet = grouped["internetService"]
    fiber, dsl = internet["Fiber_optic"], internet["DSL"]
    difference = fiber["Yes"] / fiber.total() - dsl["Yes"] / dsl.total()
    print("\n2. Does faster internet reduce churn?")
    show_rates(internet)
    if difference > 0:
        print(f"   Fiber customers left {difference * 100:.1f} percentage points more often than DSL customers.")
    elif difference < 0:
        print(f"   Fiber customers left {abs(difference) * 100:.1f} percentage points less often than DSL customers.")
    else:
        print("   Fiber and DSL customers left at the same rate.")
    print(
        "   The file records service type. Actual speeds are unknown. These rates\n"
        "   show how churn differed across groups. To find out whether a speed\n"
        "   upgrade changes churn, we'd need a comparison that accounts for other\n"
        "   differences between customers, such as contract terms."
    )


if __name__ == "__main__":
    main()
