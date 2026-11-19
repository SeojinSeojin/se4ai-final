"""Prioritize outreach using a small sample of historical response labels."""

import random
from heapq import nsmallest
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
LOOKUP_BUDGET = 64
SHORTLIST_SIZE = 10


def main():
    random.seed(42)
    source = ezr.csv(str(DATA))
    header = next(source)
    response_at = header.index("RESPONSE+")
    child_at = header.index("KIDHOME")
    teen_at = header.index("TEENHOME")

    # Use customer attributes and shopping history available before outreach.
    # Keep other goals and campaign-acceptance fields out of the model.
    fields = [
        "INCOME", "KIDHOME", "TEENHOME", "RECENCY", "AGE",
        "MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS", "MNTFISHPRODUCTS",
        "MNTSWEETPRODUCTS", "MNTGOLDPRODS",
    ]
    positions = [header.index(field) for field in fields]
    features = []
    original_rows = {}
    for number, original in enumerate(source, start=1):
        row = [number, *(original[at] for at in positions), "?"]
        features.append(row)
        original_rows[number] = original

    customers = ezr.Tbl([["CustomerX", *fields, "RESPONSE+"], *features])
    looked_up = {}

    def get_response(row):
        number = row[0]
        outcome = original_rows[number][response_at]
        looked_up[number] = outcome
        # Give acquisition a neutral score for an unavailable outcome.
        return [*row[:-1], 0.5 if outcome == "?" else outcome]

    acquired = ezr.acquire(customers, cap=LOOKUP_BUDGET, label=get_response)
    examples = [row for row in acquired if looked_up[row[0]] in (0, 1)]
    if not examples:
        print("No usable past responses were available within the lookup budget.")
        return

    def response_score(row):
        neighbors = nsmallest(
            9, ((ezr.xdist(customers, row, example), example[-1])
                for example in examples),
            key=lambda neighbor: neighbor[0],
        )
        weights = [1 / (0.05 + distance) for distance, _ in neighbors]
        return sum(weight * outcome for weight, (_, outcome)
                   in zip(weights, neighbors)) / sum(weights)

    ranked = sorted(
        ((response_score(row), row[0]) for row in customers.rows
         if row[0] not in looked_up),
        key=lambda item: (-item[0], item[1]),
    )

    def has_kids(number):
        original = original_rows[number]
        return any(original[at] != "?" and original[at] > 0
                   for at in (child_at, teen_at))

    def print_shortlist(title, candidates):
        print(f"\n{title}")
        print("  " + ", ".join(str(number) for _, number in candidates)
              if candidates else "  No eligible customers.")

    print(f"Looked up {len(looked_up)} past responses across "
          f"{len(customers.rows):,} customer records.")
    print("Each list starts with the strongest prospects based on how similar "
          "customers responded. The rankings are estimates.")
    print("Numbers identify data rows in the CSV, counting the first customer as 1.")
    print_shortlist("General outreach — contact these customers first",
                    ranked[:SHORTLIST_SIZE])
    family = [(score, number) for score, number in ranked if has_kids(number)]
    print_shortlist("Family campaign — contact these households first "
                    "(child or teen at home)", family[:SHORTLIST_SIZE])


if __name__ == "__main__":
    main()
