"""Find the strongest single churn predictor and compare internet plans."""

from bisect import bisect_left
from collections import Counter, defaultdict
from math import log2
from pathlib import Path
from random import Random

import ezr


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
LABELS = {"contract": "contract term", "tenure": "time as a customer",
          "MonthlyCharges-": "monthly charges", "TotalCharges-": "total charges"}


def load_customers():
    source = ezr.csv(str(DATA))
    names = next(source)
    names[names.index("customerID")] = "customerIDX"
    churn = names.index("churn")
    names[churn] = "churn!"
    table = ezr.Tbl([names])
    customers = [(row, int(row[churn] == "Yes"))
                 for row in source if row[churn] != "?"]
    return table, customers


def counts(customers, group):
    totals, leaving = Counter(), Counter()
    for row, left in customers:
        key = group(row)
        totals[key] += 1
        leaving[key] += left
    return totals, leaving


def grouping(column, training):
    if isinstance(column, ezr.Sym):
        return lambda row: row[column.at]
    values = sorted(row[column.at] for row, _ in training if row[column.at] != "?")
    cuts = sorted({values[len(values) * i // 8] for i in range(1, 8)}) if values else []
    return lambda row: ("?" if row[column.at] == "?"
                        else bisect_left(cuts, row[column.at]))


def loss(left, probability):
    return -log2(probability if left else 1 - probability)


def rank_facts(columns, customers):
    """Compare each fact against the overall churn rate on five held-out folds."""
    shuffled = customers.copy()
    Random(42).shuffle(shuffled)
    folds = [shuffled[i::5] for i in range(5)]
    gains = defaultdict(float)
    for i, test in enumerate(folds):
        training = [customer for j, fold in enumerate(folds) if j != i for customer in fold]
        baseline = sum(left for _, left in training) / len(training)
        baseline_loss = sum(loss(left, baseline) for _, left in test)
        for column in columns:
            group = grouping(column, training)
            totals, leaving = counts(training, group)
            test_loss = 0
            for row, left in test:
                key = group(row)
                # Pull estimates for small groups toward the overall rate.
                probability = (leaving[key] + 10 * baseline) / (totals[key] + 10)
                test_loss += loss(left, probability)
            gains[column.txt] += baseline_loss - test_loss
    return sorted(gains, key=gains.get, reverse=True)


def print_rates(totals, leaving, groups, labels=None):
    labels = labels or {}
    for group in groups:
        total = totals[group]
        if total:
            label = labels.get(group, str(group).replace("_", " "))
            print(f"  {label}: {leaving[group] / total:.1%} ({leaving[group]:,} of {total:,})")


def main():
    table, customers = load_customers()
    # The question is about churn alone. Charges are customer facts here.
    columns = [column for column in table.cols.values() if column.txt != "churn!"]
    strongest = rank_facts(columns, customers)[0]
    print(f"1. The strongest single clue is {LABELS.get(strongest, strongest)}.")
    print("   It gave the most accurate churn probabilities for customers held out of training.")
    if strongest == "contract":
        contract = table.names.index("contract")
        totals, leaving = counts(customers, lambda row: row[contract])
        print_rates(totals, leaving, ("Month_to_month", "One_year", "Two_year"))

    internet = table.names.index("internetService")
    totals, leaving = counts(customers, lambda row: row[internet])
    gap = leaving["Fiber_optic"] / totals["Fiber_optic"] - leaving["DSL"] / totals["DSL"]
    direction = "higher" if gap > 0 else "lower"
    print("\n2. Does faster internet reduce churn? These records do not establish that.")
    print_rates(totals, leaving, ("Fiber_optic", "DSL", "No"), {"No": "No internet service"})
    print(f"   Fiber customers had a {abs(gap) * 100:.1f}-percentage-point {direction} churn rate than DSL customers.")
    print("   The data records service type, and customers may also differ in price or contract term.")
    print("   This comparison cannot tell us what would happen if we upgraded a customer to fiber.")


if __name__ == "__main__":
    main()
