"""Compare one-fact churn predictions and observed rates by internet plan."""

from collections import Counter, defaultdict
from itertools import chain
from math import log2
from pathlib import Path
from random import Random

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load_customers():
    source = ezr.csv(str(DATA))
    names = next(source)
    # The source header does not mark the account ID or the churn outcome.
    names[names.index("customerID")] = "customerIDX"
    names[names.index("churn")] = "churn!"
    rows = (["?" if value == "" else value for value in row] for row in source)
    return ezr.Tbl(chain([names], rows))


def churn_facts(rows, features, churn_at):
    """Rank single facts by five-fold improvement in probability predictions."""
    rows = list(rows)
    Random(42).shuffle(rows)
    baseline_loss = 0.0
    losses = dict.fromkeys(features, 0.0)
    for fold in range(5):
        test = rows[fold::5]
        train = [row for i, row in enumerate(rows) if i % 5 != fold]
        baseline = sum(row[churn_at] == "Yes" for row in train) / len(train)
        baseline_loss -= sum(
            log2(baseline if row[churn_at] == "Yes" else 1 - baseline)
            for row in test
        )
        for at in features:
            totals = Counter(row[at] for row in train if row[at] != "?")
            exits = Counter(
                row[at] for row in train if row[at] != "?" and row[churn_at] == "Yes"
            )
            for row in test:
                value = row[at]
                # Pull small groups toward the training fold's overall churn rate.
                rate = (exits[value] + 10 * baseline) / (totals[value] + 10)
                losses[at] -= log2(rate if row[churn_at] == "Yes" else 1 - rate)
    winner = min(losses, key=losses.get)
    return winner, 1 - losses[winner] / baseline_loss


def rates(rows, group_at, churn_at):
    groups = defaultdict(Counter)
    for row in rows:
        if row[group_at] != "?":
            groups[row[group_at]][row[churn_at]] += 1
    return groups


def print_rate(label, counts):
    total = counts.total()
    print(f"  {label}: {counts['Yes'] / total:.1%} left ({counts['Yes']:,} of {total:,}).")


def main():
    table = load_customers()
    churn_at = table.names.index("churn!")
    rows = [row for row in table.rows if row[churn_at] in ("Yes", "No")]
    winner, improvement = churn_facts(rows, [col.at for col in table.x], churn_at)

    labels = {
        "Month_to_month": "Month-to-month",
        "One_year": "One-year contract",
        "Two_year": "Two-year contract",
        "Fiber_optic": "Fiber optic",
        "No": "No internet service",
    }
    name = table.names[winner]
    fact = "Contract type" if name == "contract" else name
    print(f"1. {fact} was the strongest single clue that a customer might leave.")
    print(f"   It reduced churn prediction error by {improvement:.0%} on held-out customers")
    print("   compared with using the same churn probability for everyone.")
    by_fact = rates(rows, winner, churn_at)
    for value, counts in sorted(by_fact.items(), key=lambda item: str(item[0])):
        print_rate(labels.get(value, value), counts)

    internet_at = table.names.index("internetService")
    by_plan = rates(rows, internet_at, churn_at)
    difference = (
        by_plan["Fiber_optic"]["Yes"] / by_plan["Fiber_optic"].total()
        - by_plan["DSL"]["Yes"] / by_plan["DSL"].total()
    )
    direction = "higher" if difference >= 0 else "lower"
    print(f"\n2. Fiber churn was {100 * abs(difference):.1f} percentage points {direction} than DSL churn.")
    for plan in ("Fiber_optic", "DSL", "No"):
        print_rate(labels.get(plan, plan), by_plan[plan])
    print("   The data reports service type rather than measured speed. Customers")
    print("   on different plans may also differ in price, contract, or tenure,")
    print("   so these rates cannot tell us whether a speed upgrade reduces churn.")


if __name__ == "__main__":
    main()
