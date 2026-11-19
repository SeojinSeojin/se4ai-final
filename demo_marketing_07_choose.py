"""Rank customers for two campaigns using a shared, small response sample."""

from random import Random

from demo_marketing_01_remember import load_customers
from demo_marketing_02_guess import OUTREACH, RESPONSE, predict_from_neighbors

RESPONSE_BUDGET = 64
NEIGHBORS = 16
SHORTLIST_SIZE = 10


def print_shortlist(title, ranked):
    print(f"\n{title}")
    if not ranked:
        print("No eligible customers found.")
        return
    print(f"Start at the top of this list of {min(SHORTLIST_SIZE, len(ranked))}.")
    for score, record, _ in ranked[:SHORTLIST_SIZE]:
        print(f"  Record {record:>4} — {score:.0%} of similar customers said yes")


def main():
    customers = list(load_customers())
    Random(42).shuffle(customers)
    sample = customers[:RESPONSE_BUDGET]
    candidates = customers[RESPONSE_BUDGET:]
    history = [row for _, row in sample if row.get(RESPONSE) in (0, 1)]
    if not history:
        print("The sampled records have no known responses to rank either campaign.")
        return

    neighbors = min(NEIGHBORS, len(history))
    predict = predict_from_neighbors(history, OUTREACH, (RESPONSE,), neighbors)
    ranked = sorted(
        ((predict(row)[0], record, row) for record, row in candidates),
        key=lambda result: (-result[0], result[1]),
    )

    print(f"Both lists use the same {len(sample):,} randomly selected past-response lookups "
          f"({len(history):,} usable).")
    print(f"We ranked the other {len(candidates):,} customers without using their responses.")
    print(f"Scores use the {neighbors} most similar customers in the sample, based on "
          "household and shopping history and earlier campaign activity.")
    print("Record numbers count customer rows from 1 below the CSV header and break score ties.")

    print_shortlist("Who should get the first calls or mailings?", ranked)
    families = [result for result in ranked
                if result[2].get("KIDHOME", 0) > 0 or result[2].get("TEENHOME", 0) > 0]
    print_shortlist("Who should get the family offer? (Children or teens at home)", families)


if __name__ == "__main__":
    main()
