"""Prioritize campaign contacts using a small historical response budget."""

from pathlib import Path
import random

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
LOOKUP_BUDGET = 32
SHORTLIST_SIZE = 10
NEIGHBORS = 7


def response_score(table, customer, examples):
    """Estimate response affinity from nearby customers with known outcomes."""
    distances = [
        (ezr.xdist(table, customer, original), outcome)
        for original, outcome in examples
        if original is not customer
    ]
    nearest = sorted(distances, key=lambda pair: pair[0])[:NEIGHBORS]
    # Keep a single very close match from dominating the estimate.
    weights = [1 / (0.1 + distance) for distance, _ in nearest]
    return sum(
        weight * response for weight, (_, response) in zip(weights, nearest)
    ) / sum(weights)


def print_shortlist(title, customers):
    print(f"\n{title}")
    for rank, (score, record, _) in enumerate(customers[:SHORTLIST_SIZE], 1):
        print(f"  {rank:2}. Customer record {record:4}  |  response score {score * 100:.0f}/100")


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    response_at = names.index("RESPONSE+")
    kids_at = names.index("KIDHOME")
    teens_at = names.index("TEENHOME")

    # The campaign asks specifically about response. Keep the other goals
    # out of both the acquisition objective and the similarity calculation.
    model_names = [
        name + "X" if at != response_at and name.endswith(("+", "-")) else name
        for at, name in enumerate(names)
    ]

    # The CSV stands in for a historical archive. Only the lookup callback
    # can supply outcomes to the model, and the customer table starts masked.
    history = {}
    customers = []
    for record, row in enumerate(source, 1):
        history[record] = row[response_at]
        row[response_at] = "?"
        customers.append(row)

    table = ezr.Tbl([model_names, *customers])
    record_for = {id(row): record for record, row in enumerate(customers, 1)}
    looked_up = set()

    def lookup(row):
        record = record_for[id(row)]
        looked_up.add(record)
        labeled = row.copy()
        labeled[response_at] = history[record]
        return labeled

    random.seed(ezr.the.Seed)
    ezr.acquire(table, cap=LOOKUP_BUDGET, label=lookup)
    examples = [(customers[record - 1], history[record]) for record in sorted(looked_up)]

    # Tie-break by record number so the call order is reproducible.
    ranked = sorted(
        (
            (-response_score(table, row, examples), record, row)
            for record, row in enumerate(customers, 1)
        ),
        key=lambda item: (item[0], item[1]),
    )
    ranked = [(-score, record, row) for score, record, row in ranked]
    families = [
        item for item in ranked
        if any(
            item[2][at] != "?" and item[2][at] > 0
            for at in (kids_at, teens_at)
        )
    ]

    print(f"Used {len(looked_up)} past responses for {len(customers):,} customers "
          f"({len(looked_up) / len(customers):.1%}). Both lists share this budget.")
    print("Customer record 1 is the first data row after the CSV header.")
    print("Higher scores mean stronger matches to past responders. "
          "Use the scores to set contact order.")
    print_shortlist("General campaign — contact these customers first", ranked)
    print_shortlist(
        f"Family campaign — top picks among {len(families):,} households "
        "with a child or teen at home",
        families,
    )
    if {item[1] for item in ranked[:SHORTLIST_SIZE]} & {
        item[1] for item in families[:SHORTLIST_SIZE]
    }:
        print("\nSome customers appear on both lists. "
              "Count each customer once if running both campaigns.")


if __name__ == "__main__":
    main()
