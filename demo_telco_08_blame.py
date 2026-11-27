"""Rank individual churn signals and compare fiber with DSL."""

from bisect import bisect_left
from collections import Counter, defaultdict
from math import log2
from statistics import quantiles

from demo_marketing_01_remember import read_moot
from demo_telco_01_remember import DATA, SERVICES, tenure_band
from demo_telco_03_remember import print_rates
from demo_telco_07_blame import churn_difference, churned, estimate, within_groups


INTERNET = "internetService"
INTERNET_LABELS = {"Fiber_optic": "Fiber", "DSL": "DSL", "No": "No internet"}


def churn_groups(rows, field):
    values = [row[field] for row in rows if row[field] not in (None, "")]
    cuts = []
    if field[0].isupper() and len(set(values)) > 4:
        cuts = quantiles(values, method="inclusive")

    groups = defaultdict(Counter)
    for row in rows:
        value = row[field]
        if value in (None, ""):
            label = "Unknown"
        elif field == "tenure":
            label = tenure_band(value)
        elif cuts:
            label = f"Band {1 + bisect_left(cuts, value)}"
        else:
            label = INTERNET_LABELS.get(value, value) if field == INTERNET else value
            label = str(label).replace("_", " ")
        groups[label][row["churn"]] += 1
    return groups


def remaining_uncertainty(groups):
    total = sum(sum(counts.values()) for counts in groups.values())
    return -sum(count / total * log2(count / sum(counts.values()))
                for counts in groups.values() for count in counts.values())


def main():
    rows = [row for row in read_moot(DATA) if row["churn"] in ("Yes", "No")]
    candidates = {field: churn_groups(rows, field) for field in rows[0]
                  if field not in ("customerID", "churn")}
    winner = min(candidates, key=lambda field: remaining_uncertainty(candidates[field]))
    labels = {"contract": "Contract type", "tenure": "Time with the company", **SERVICES}

    print("Which single customer fact tells us the most about churn?")
    print(f"{labels.get(winner, winner)} was the strongest single signal across "
          f"{len(rows):,} customer records.")
    print_rates(candidates[winner])
    print("The ranking measures how much each fact reduces uncertainty about who left. "
          "It uses tenure bands and groups dollar amounts into four bands.")

    print("\nDid customers with faster internet leave less often?")
    print_rates(churn_groups(rows, INTERNET))

    broadband = [row for row in rows if row[INTERNET] in ("Fiber_optic", "DSL")
                 and row["tenure"] not in (None, "") and row["contract"] not in (None, "")]
    fiber, outcome = within_groups(
        broadband, (), (lambda row: row[INTERNET] == "Fiber_optic", churned)
    )
    difference = churn_difference(*estimate(fiber, outcome))
    print(f"Among customers with the same contract type and similar time with the company, "
          f"fiber was associated with {difference} in churn compared with DSL.")
    print("Fiber customers left more often, even in that comparison. The records identify "
          "service type, and they cannot establish what would happen if a customer upgraded.")


if __name__ == "__main__":
    main()
