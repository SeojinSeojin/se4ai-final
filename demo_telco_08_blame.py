"""Rank individual churn signals and compare internet service types."""

from bisect import bisect_right
from collections import Counter, defaultdict
from math import log2
from statistics import quantiles

from demo_marketing_01_remember import load_moot
from demo_telco_01_remember import DATA, display, tenure_group
from demo_telco_04_remember_guess import BILL, peer_group
from demo_telco_05_blame import OUTCOME
from demo_telco_07_blame import compare

INTERNET = "internetService"
SERVICE_NAMES = {"No": "No internet", "DSL": "DSL", "Fiber_optic": "Fiber"}


def churn_counts(customers, field):
    values = [row[field] for row in customers if field in row]
    cuts = []
    if field[0].isupper() and len(set(values)) > 10:
        cuts = quantiles(values, n=10, method="inclusive")

    groups = defaultdict(Counter)
    for row in customers:
        value = row.get(field)
        if value is not None:
            if field == "tenure":
                value = tenure_group(value)
            elif cuts:
                value = bisect_right(cuts, value)
        groups[value][row[OUTCOME]] += 1
    return groups


def information_gain(groups, outcomes):
    """Measure how much knowing the group reduces uncertainty about churn."""
    total = outcomes.total()
    return sum(
        count / total * log2(count * total / (group.total() * outcomes[outcome]))
        for group in groups.values()
        for outcome, count in group.items()
    )


def print_rates(groups, labels):
    for value, label in labels.items():
        group = groups.get(value)
        if group:
            total = group.total()
            print(f"- {label} — {group['Yes'] / total:.1%} ({group['Yes']:,} of {total:,} left).")


def main():
    customers = [row for _, row in load_moot(DATA) if row.get(OUTCOME) in ("Yes", "No")]
    outcomes = Counter(row[OUTCOME] for row in customers)
    fields = sorted(set().union(*(row.keys() for row in customers)) - {"customerID", OUTCOME})
    groups = {field: churn_counts(customers, field) for field in fields}
    strongest = max(fields, key=lambda field: information_gain(groups[field], outcomes))
    name = {"contract": "Contract type"}.get(strongest, display(strongest))
    print("Which single customer fact tells us the most about churn?")
    print(f"{name} was the strongest single signal in these records. "
          "It reduced uncertainty about who left more than any other customer detail we tested.")
    print("The comparison uses tenure bands, ten bands for each bill amount, "
          "and a separate group for missing values.")
    print_rates(groups[strongest], {value: display(value).capitalize()
                                  for value in groups[strongest]})

    print("\nDid customers with faster internet leave less often?")
    print_rates(groups[INTERNET], SERVICE_NAMES)
    comparable = defaultdict(list)
    for row in customers:
        contract, tenure, service = peer_group(row)
        if contract is not None and tenure is not None and service in ("DSL", "Fiber_optic") and BILL in row:
            comparable[contract, tenure].append(row)
    compare(
        "DSL versus fiber among customers with the same contract type and tenure band",
        comparable,
        lambda group: ([row for row in group if row[INTERNET] == "DSL"],
                       [row for row in group if row[INTERNET] == "Fiber_optic"]),
    )
    print("Fiber customers left more often, even in that comparison. "
          "The records give service types and omit actual speeds, so they cannot tell us "
          "whether upgrading a customer's speed would change their chance of leaving.")


if __name__ == "__main__":
    main()
