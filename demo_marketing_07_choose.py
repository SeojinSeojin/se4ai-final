"""Use a small sample of past campaign responses to prioritize outreach."""

import random
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
LOOKUP_LIMIT = 30
INITIAL_LOOKUPS = 16
FALLBACK_LOOKUPS = 20
SHORTLIST_SIZE = 10


def learn(pool, header, response_at, look_up_response):
    table = ezr.Tbl([header, *pool])
    sampled = set()

    def label(row):
        sampled.add(id(row))
        return look_up_response(row)

    labeled = ezr.acquire(table, cap=LOOKUP_LIMIT, label=label)
    outcomes = {row[response_at] for row in labeled}
    if not {0, 1} <= outcomes:
        # With only one outcome, use random exploration until both appear.
        remaining = [row for row in pool if id(row) not in sampled]
        for row in random.sample(remaining, min(FALLBACK_LOOKUPS, len(remaining))):
            observed = label(row)
            labeled.append(observed)
            outcomes.add(observed[response_at])
            if {0, 1} <= outcomes:
                break
    return table, labeled


def report(title, table, labeled, response_at, record_numbers, looked_up):
    responders = [row for row in labeled if row[response_at] == 1]
    candidates = [row for row in table.rows if id(row) not in looked_up]

    def priority(row):
        # Break ties within a tree segment by similarity to a known responder.
        distance = min((ezr.xdist(table, row, other) for other in responders),
                       default=0)
        return rank(row), distance, record_numbers[id(row)]

    print(f"\n{title}")
    print(f"Used {len(labeled)} past responses to rank a pool of "
          f"{len(table.rows):,} customers.")
    if not responders or len(responders) == len(labeled):
        print("This sample did not contain both responders and nonresponders, "
              "so it cannot support a response-based shortlist.")
        return
    rank = ezr.ranker(ezr.clone(table, labeled))
    shortlist = sorted(candidates, key=priority)[:SHORTLIST_SIZE]
    print("Contact in this order (CSV customer record numbers):")
    print(", ".join(str(record_numbers[id(row)]) for row in shortlist))


def main():
    random.seed(ezr.the.Seed)
    # A wider random start gives a rare response more chances to appear.
    ezr.the.Start = INITIAL_LOOKUPS
    records = ezr.csv(str(DATA))
    names = next(records)
    response_at = names.index("RESPONSE+")
    kid_at = names.index("KIDHOME")
    teen_at = names.index("TEENHOME")

    # Only response is a target. Keep the other marked outcomes out of
    # the predictors so ezr never uses them to select or rank customers.
    header = [
        name + "X" if at != response_at and name.endswith(("+", "-")) else name
        for at, name in enumerate(names)
    ]
    pool, families = [], []
    record_numbers, source_rows, looked_up = {}, {}, {}
    for number, source in enumerate(records, start=1):
        row = source.copy()
        row[response_at] = "?"
        pool.append(row)
        record_numbers[id(row)] = number
        source_rows[id(row)] = source
        if any(row[at] != "?" and row[at] > 0 for at in (kid_at, teen_at)):
            families.append(row)

    def look_up_response(row):
        key = id(row)
        if key not in looked_up:
            labeled = row.copy()
            labeled[response_at] = source_rows[key][response_at]
            looked_up[key] = labeled
        return looked_up[key]

    general_table, general_labels = learn(pool, header, response_at, look_up_response)
    family_table, family_labels = learn(families, header, response_at, look_up_response)

    print("Campaign response priorities")
    print("Customer record 1 is the first data row after the CSV header.")
    report("General campaign", general_table, general_labels, response_at,
           record_numbers, looked_up)
    report("Family campaign (children or teenagers at home)", family_table,
           family_labels, response_at, record_numbers, looked_up)
    print(f"\nTotal past responses looked up: {len(looked_up)} of {len(pool):,}.")
    print("Shortlisted customers' past responses were withheld from the analysis. "
          "The order is an estimate from the small sample.")


if __name__ == "__main__":
    main()
