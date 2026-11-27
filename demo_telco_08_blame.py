"""Rank single churn predictors and compare fiber with DSL."""

from bisect import bisect_left
from collections import defaultdict
from random import Random
from statistics import mean, quantiles

from demo_telco_01_remember import DATA, GROUP_FIELDS, customers
from demo_telco_02_remember import MONTHLY
from demo_telco_06_blame import left
from demo_telco_07_blame import churn_difference, within_groups

CONTRACT_NAMES = {"Month_to_month": "Month-to-month", "One_year": "One-year", "Two_year": "Two-year"}
INTERNET = "internetService"
SERVICE_NAMES = {"Fiber_optic": "Fiber", "DSL": "DSL", "No": "No internet service"}


def groups_for(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return groups


def prediction_error(field, folds):
    squared_error = 0
    for index, test in enumerate(folds):
        train = [row for fold in folds[:index] + folds[index + 1:] for row in fold]
        baseline = mean(map(left, train))
        cuts = ()
        if field == "tenure" or field[0].isupper():
            values = [float(row[field]) for row in train if row[field] is not None]
            if values:
                cuts = quantiles(values, n=5, method="inclusive")

        def group(row):
            value = row[field]
            return bisect_left(cuts, float(value)) if cuts and value is not None else value

        rates = {key: mean(map(left, rows)) for key, rows in groups_for(train, group).items()}
        squared_error += sum((left(row) - rates.get(group(row), baseline)) ** 2 for row in test)
    return squared_error / sum(map(len, folds))


def show_rates(groups, names):
    for value, rows in groups.items():
        departed = sum(map(left, rows))
        label = names.get(value, str(value).replace("_", " "))
        print(f"  {label}: {departed / len(rows):.1%} left ({departed:,} of {len(rows):,}).")


def main():
    rows = [row for _, row in customers(DATA) if row["churn"] in {"Yes", "No"}]
    Random(42).shuffle(rows)
    folds = [rows[index::5] for index in range(5)]
    fields = [field for field in rows[0] if field not in {"customerID", "churn"}]
    winner = min(fields, key=lambda field: prediction_error(field, folds))
    print("1. Which single customer fact best predicts churn?")
    label = "Contract type" if winner == "contract" else GROUP_FIELDS.get(winner, winner)
    print(f"{label} gave the most accurate churn probabilities")
    print("when each customer fact was tested on records set aside from training.")
    winner_groups = groups_for(rows, lambda row: row[winner])
    names = CONTRACT_NAMES if winner == "contract" else {}
    show_rates(winner_groups, names)

    print("\n2. Does faster internet reduce churn?")
    service_groups = groups_for(rows, lambda row: row[INTERNET])
    show_rates({value: service_groups[value] for value in SERVICE_NAMES}, SERVICE_NAMES)
    broadband = [row for row in service_groups["Fiber_optic"] + service_groups["DSL"]
                 if all(row[field] is not None for field in ("contract", "tenure", MONTHLY))]
    fiber, _, churn = within_groups(broadband, (), lambda row: row[INTERNET] == "Fiber_optic")
    print(f"Among {len(churn):,} customers compared within the same contract type and")
    print(f"tenure band, the fiber–DSL churn difference was {churn_difference(fiber, churn)}.")
    print("Fiber customers left more often. The records show an association by service")
    print("type and cannot tell us whether changing a customer's speed would change churn.")


if __name__ == "__main__":
    main()
