"""Find the strongest single churn signal and compare fiber with DSL."""

from bisect import bisect_right
from collections import Counter
from random import Random
from statistics import quantiles

from demo_telco_01_remember import DATA, GROUP_FIELDS, display, read_customers
from demo_telco_07_blame import BUNDLE, churned, comparisons, controls, estimate, report


def single_fact_error(folds, field):
    """Score churn rates on customers held out from each fold's estimates."""
    error = 0
    for index, test in enumerate(folds):
        train = [row for i, fold in enumerate(folds) if i != index for row in fold]
        baseline = sum(map(churned, train)) / len(train)
        numeric = field[0].isupper() or field == "tenure"
        cuts = []
        if numeric:
            values = [float(row[field]) for row in train if row[field] is not None]
            if len(set(values)) > 4:
                cuts = sorted(set(quantiles(values, n=4)))

        def group(row):
            value = row[field]
            return bisect_right(cuts, float(value)) if cuts and value is not None else value

        totals = Counter(map(group, train))
        departures = Counter(group(row) for row in train if churned(row))
        rates = {key: departures[key] / total for key, total in totals.items()}
        error += sum((churned(row) - rates.get(group(row), baseline)) ** 2 for row in test)
    return error


def show_rates(rows, field, levels):
    totals = Counter(row[field] for row in rows)
    departures = Counter(row[field] for row in rows if churned(row))
    for level, label in levels:
        total = totals[level]
        if total:
            left = departures[level]
            print(f"  {label} — {left / total:.1%} left ({left:,} of {total:,}).")


def strongest_fact(rows):
    shuffled = rows.copy()
    Random(42).shuffle(shuffled)
    folds = [shuffled[i::5] for i in range(5)]
    fields = [field for field in rows[0] if field not in {"customerID", "churn"}]
    winner = min(fields, key=lambda field: single_fact_error(folds, field))
    label = "Contract type" if winner == "contract" else GROUP_FIELDS.get(winner, winner)
    print("1. Which single customer detail best predicts who leaves?")
    print(f"  {label} was the strongest single clue in these records.")
    print("  We compared one detail at a time by checking how accurately it estimated "
          "churn for customers held out of the calculation. We grouped continuous numbers "
          "into four groups and treated time as a customer as a number of months.")
    if winner == "contract":
        show_rates(rows, winner, [
            (level, display(level).capitalize())
            for level in ("Month_to_month", "One_year", "Two_year")
        ])


def fiber_comparison(rows):
    field = "internetService"
    print("\n2. Does faster internet reduce churn?")
    show_rates(rows, field, [("Fiber_optic", "Fiber"), ("DSL", "DSL"), ("No", "No internet")])

    def fiber(row):
        return row[field] == "Fiber_optic"

    bundle = tuple(name for name in BUNDLE if name != field)
    required = (*bundle, "tenure", "paymentMethod", "paperlessBilling")
    eligible = [row for row in rows if row[field] in {"Fiber_optic", "DSL"}
                and all(row[name] is not None for name in required)]
    groups = comparisons(eligible, bundle, fiber)
    print(f"  Compared {sum(map(len, groups)):,} fiber and DSL customers with the same "
          "contract type and other recorded services, allowing for time as a customer "
          "and billing preferences.")
    report("Adjusted churn difference for fiber versus DSL",
           estimate(groups, fiber, churned, controls(groups)))
    print("  Fiber customers left more often in these records. The data record service type "
          "and cannot tell us whether increasing a customer's speed would change their "
          "likelihood of leaving.")


def main():
    rows = [row for _, row in read_customers(DATA) if row["churn"] in {"Yes", "No"}]
    strongest_fact(rows)
    fiber_comparison(rows)


if __name__ == "__main__":
    main()
