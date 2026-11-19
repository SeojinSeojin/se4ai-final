"""Compare single-field churn predictions and observed internet churn rates."""

from collections import Counter, defaultdict
from math import log2
from pathlib import Path
from random import Random
from statistics import quantiles
from bisect import bisect_right

import ezr


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load():
    records = ezr.csv(str(DATA))
    header = next(records)
    # Declare the identifier and the outcome explicitly for ezr.
    header[header.index("customerID")] = "customerIDX"
    header[header.index("churn")] = "churn!"
    return ezr.Tbl([header, *(["?" if value == "" else value for value in row]
                             for row in records)])


def rank_fields(table, outcome):
    """Score each field by held-out improvement in churn log loss."""
    rows = [row for row in table.rows if row[outcome] in ("Yes", "No")]
    Random(42).shuffle(rows)
    scores = Counter()
    # Charges are also customer facts, though their headers mark them as goals.
    fields = [col for col in table.cols.values() if col.at != outcome]
    for fold in range(5):
        training = [row for i, row in enumerate(rows) if i % 5 != fold]
        testing = rows[fold::5]
        baseline = sum(row[outcome] == "Yes" for row in training) / len(training)
        for col in fields:
            values = [row[col.at] for row in training if row[col.at] != "?"]
            cuts = (sorted(set(quantiles(values, n=5, method="inclusive")))
                    if isinstance(col, ezr.Num) and len(set(values)) > 5 else [])

            def group(value):
                return bisect_right(cuts, value) if cuts and value != "?" else value

            totals, departures = Counter(), Counter()
            for row in training:
                key = group(row[col.at])
                totals[key] += 1
                departures[key] += row[outcome] == "Yes"
            for row in testing:
                key = group(row[col.at])
                # Shrink sparse groups toward the training-set churn rate.
                rate = (departures[key] + 10 * baseline) / (totals[key] + 10)
                if row[outcome] == "Yes":
                    scores[col.txt] += log2(rate / baseline)
                else:
                    scores[col.txt] += log2((1 - rate) / (1 - baseline))
    return {field: gain / len(rows) for field, gain in scores.items()}


def churn_counts(rows, field, outcome):
    totals, departures = Counter(), Counter()
    for row in rows:
        if row[field] != "?" and row[outcome] in ("Yes", "No"):
            totals[row[field]] += 1
            departures[row[field]] += row[outcome] == "Yes"
    return totals, departures


def comparable_rates(table, internet, outcome):
    """Compare DSL and fiber using the same contract and tenure mix."""
    contract, tenure = map(table.names.index, ("contract", "tenure"))
    strata = defaultdict(list)
    for row in table.rows:
        if row[internet] in ("DSL", "Fiber_optic") and "?" not in (row[contract], row[tenure]):
            strata[row[contract], int(row[tenure]) // 12].append(row)
    weighted_rates = Counter()
    weight_sum = 0
    for rows in strata.values():
        totals, departures = churn_counts(rows, internet, outcome)
        weight = min(totals["DSL"], totals["Fiber_optic"])
        if weight:
            weight_sum += weight
            for service in ("DSL", "Fiber_optic"):
                weighted_rates[service] += weight * departures[service] / totals[service]
    return {service: rate / weight_sum for service, rate in weighted_rates.items()}


def main():
    table = load()
    outcome = table.names.index("churn!")
    internet = table.names.index("internetService")
    scores = rank_fields(table, outcome)
    winner = max(scores, key=scores.get)

    print("Which customer fact tells us the most about churn?")
    label = "Contract type" if winner == "contract" else winner.rstrip("+-")
    print(f"{label} was the best single predictor on held-out customers.")
    print("Observed churn by contract type:")
    totals, departures = churn_counts(table.rows, table.names.index("contract"), outcome)
    for contract in ("Month_to_month", "One_year", "Two_year"):
        print(f"  {contract.replace('_', ' ').capitalize()}: "
              f"{departures[contract] / totals[contract]:.1%} ({totals[contract]:,} customers)")

    print("\nDoes faster internet reduce churn?")
    print("Observed churn by internet service:")
    totals, departures = churn_counts(table.rows, internet, outcome)
    for service, label in (("DSL", "DSL"), ("Fiber_optic", "Fiber"), ("No", "No internet")):
        print(f"  {label}: {departures[service] / totals[service]:.1%} "
              f"({totals[service]:,} customers)")
    rates = comparable_rates(table, internet, outcome)
    print(f"With the same mix of contract types and time as a customer, "
          f"estimated churn was {rates['Fiber_optic']:.1%} for fiber "
          f"and {rates['DSL']:.1%} for DSL.")
    print("Fiber customers left more often in this dataset. The data records service "
          "type rather than measured speed, and it cannot tell us whether upgrading "
          "a customer would change their likelihood of leaving.")


if __name__ == "__main__":
    main()
