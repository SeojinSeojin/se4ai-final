"""Compare single customer facts and report churn by internet service."""

from bisect import bisect_right
from collections import Counter
from math import log2
from pathlib import Path
from random import Random

import ezr


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def loss(left, probability):
    return -log2(probability if left else 1 - probability)


def compare_facts(rows, columns, churn_at):
    """Measure the reduction in prediction loss on held-out customers."""
    rows = list(rows)
    Random(42).shuffle(rows)
    fold_losses = Counter()
    baseline_loss = 0
    for fold in range(5):
        train = [row for i, row in enumerate(rows) if i % 5 != fold]
        test = rows[fold::5]
        base_rate = sum(row[churn_at] == "Yes" for row in train) / len(train)
        baseline_loss += sum(loss(row[churn_at] == "Yes", base_rate) for row in test)

        for col in columns:
            values = sorted(row[col.at] for row in train if row[col.at] != "?")
            cuts = []
            if isinstance(col, ezr.Num) and values:
                cuts = sorted({values[len(values) * i // 10] for i in range(1, 10)})

            def group(value):
                return bisect_right(cuts, value) if cuts and value != "?" else value

            counts = Counter()
            departures = Counter()
            for row in train:
                if row[col.at] != "?":
                    key = group(row[col.at])
                    counts[key] += 1
                    departures[key] += row[churn_at] == "Yes"

            for row in test:
                key = group(row[col.at])
                # Shrink sparse groups toward the training set's overall rate.
                rate = (departures[key] + 5 * base_rate) / (counts[key] + 5)
                fold_losses[col.txt] += loss(row[churn_at] == "Yes", rate)

    return {
        name: 100 * (baseline_loss - total) / baseline_loss
        for name, total in fold_losses.items()
    }


def print_rates(rows, group_at, churn_at, order):
    totals = Counter(row[group_at] for row in rows)
    departures = Counter(row[group_at] for row in rows if row[churn_at] == "Yes")
    for value in order:
        if not totals[value]:
            continue
        label = value.replace("_", " ")
        if value == "No":
            label = "No internet service"
        print(f"  {label}: {departures[value] / totals[value]:.1%} "
              f"({departures[value]:,} of {totals[value]:,} customers)")


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    columns = [
        ezr.Col(name, at)
        for at, name in enumerate(names)
        if not name.endswith("X") and name not in {"churn", "customerID"}
    ]
    churn_at = names.index("churn")
    rows = [
        ["?" if value == "" else value for value in row]
        for row in source
        if row[churn_at] in {"Yes", "No"}
    ]
    scores = compare_facts(rows, columns, churn_at)
    best = max(scores, key=scores.get)
    print(f"1. The strongest single clue is {best.lower()} type." if best == "contract"
          else f"1. The strongest single clue is {best.rstrip('+-')}.")
    print(f"   It improved churn predictions by {scores[best]:.1f}% on held-out "
          "customers, measured by how well the predicted probabilities matched outcomes.")
    if best == "contract":
        print_rates(rows, names.index(best), churn_at,
                    ("Month_to_month", "One_year", "Two_year"))

    print("\n2. Fiber customers left more often than DSL customers in this dataset.")
    print_rates(rows, names.index("internetService"), churn_at, ("Fiber_optic", "DSL", "No"))
    print("   The data records service type rather than actual speed. Customers may also "
          "differ in price and contract terms, so these rates cannot tell us whether "
          "an upgrade would reduce churn.")


if __name__ == "__main__":
    main()
