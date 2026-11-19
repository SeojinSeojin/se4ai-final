"""Build two contact lists from a single budget of past-response lookups."""

from pathlib import Path
import random

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
LOOKUP_BUDGET = 50
CONTACTS_PER_CAMPAIGN = 20
SEED = 42


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    response = header.index("RESPONSE+")
    child = header.index("KIDHOME")
    teen = header.index("TEENHOME")

    # The response is the only objective. Purchase counts and other customer
    # history can be predictors if they were known before the measured offer.
    names = [
        name if at == response or name.endswith("X") else name.rstrip("+-")
        for at, name in enumerate(header)
    ]
    rows_by_record = {}
    lookup_rows = {}
    for record, original in enumerate(source, start=1):
        masked = original.copy()
        masked[response] = "?"
        rows_by_record[record] = masked
        lookup_rows[id(masked)] = (record, original)

    queried = set()

    def look_up(masked):
        record, original = lookup_rows[id(masked)]
        queried.add(record)
        return original

    random.seed(SEED)
    pool = ezr.Tbl([names, *rows_by_record.values()])
    # Let acquisition consider the whole pool instead of its default subsample.
    ezr.the.Few = len(pool.rows)
    ezr.the.Start = 12
    ezr.the.Leaf = 8
    labeled = ezr.acquire(pool, cap=LOOKUP_BUDGET, label=look_up)
    known = [row for row in labeled if row[response] != "?"]
    if not known:
        print("No past responses were available to build either contact list.")
        return
    score = ezr.ranker(ezr.clone(pool, known))

    ranked = [record for record in rows_by_record if record not in queried]
    random.Random(SEED).shuffle(ranked)
    ranked.sort(key=lambda record: score(rows_by_record[record]))

    def has_children(record):
        row = rows_by_record[record]
        return any(row[at] != "?" and row[at] > 0 for at in (child, teen))

    general = ranked[:CONTACTS_PER_CAMPAIGN]
    family = [record for record in ranked if has_children(record)][:CONTACTS_PER_CAMPAIGN]

    print(f"Used {len(queried)} past-response lookups for {len(pool.rows):,} customers.")
    print("After an initial random sample, the remaining lookups focused on")
    print("customers whose purchase and campaign history resembled past responders.")
    print("The same model ranks both lists. Equal scores are ordered by a fixed draw.")
    print("Each number is a CSV data record, counting the first customer as 1.")
    print("Lists contain customers whose past response was left unread.")
    print()
    print(f"General campaign | First {len(general)} customers to contact")
    print(", ".join(map(str, general)))
    print()
    print(f"Family campaign | First {len(family)} customers to contact")
    print("Eligible households report at least one child or teenager at home.")
    print(", ".join(map(str, family)))
    print(f"\n{len(set(general) & set(family))} customers appear on both lists.")


if __name__ == "__main__":
    main()
