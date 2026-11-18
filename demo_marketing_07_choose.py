"""Choose two outreach lists with one small budget for past response lookups."""

from pathlib import Path
import random

import ezr
from demo_marketing_02_guess import CAMPAIGN_FIELDS
from demo_marketing_06_justify import CONTACT_LIMIT


def shortlist(title, candidates, model, table):
    print(f"\n{title}")
    scored = []
    for row in candidates:
        examples = ezr.leaf(model, row).rows
        accepted = sum(example[-1] for example in examples)
        distance = sum(ezr.xdist(table, row, example) for example in examples) / len(examples)
        scored.append((-accepted / len(examples), distance, row[0], accepted, len(examples)))
    if not scored:
        print("  No eligible customers.")
    for _, _, record, accepted, total in sorted(scored)[:CONTACT_LIMIT]:
        print(f"  Record {record:>4}    {accepted} of {total} similar customers accepted")


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    rows = ezr.csv(str(path))
    names = next(rows)
    inputs = [name for name in names if name in CAMPAIGN_FIELDS]
    columns = [names.index(name) for name in inputs]
    response = names.index("RESPONSE+")
    past = {}
    candidates = []
    for record, row in enumerate(rows, start=1):
        past[record] = row
        candidates.append([record, *(row[i] for i in columns), "?"])
    table = ezr.Tbl([["RecordX", *(name.rstrip("+-") for name in inputs),
                      "Response+"], *candidates])

    looked_up = set()

    def lookup(row):
        record = row[0]
        looked_up.add(record)
        value = past[record][response]
        # Acquisition needs a numeric goal. Give missing outcomes a neutral
        # value and leave them out of the model fitted below.
        return [*row[:-1], 0.5 if value == "?" else value]

    if not candidates:
        print("The file contains no customer records.")
        return
    random.seed(42)
    labeled = (ezr.acquire(table, cap=ezr.the.Stop, label=lookup)
               if len(candidates) >= ezr.the.Start
               else [lookup(row) for row in candidates])
    known = [row for row in labeled if row[-1] in (0, 1)]
    print(f"Looked up {len(looked_up):,} past responses out of {len(candidates):,} "
          f"customer records ({len(looked_up) / len(candidates):.1%}).")
    if not known:
        print("No recorded responses were found. Neither campaign can be ranked.")
        return
    model = ezr.tree(ezr.clone(table, known), known)
    unseen = [row for row in candidates if row[0] not in looked_up]
    kids = [1 + inputs.index(name) for name in ("KIDHOME", "TEENHOME")]
    families = [row for row in unseen if any(row[i] != "?" and row[i] > 0 for i in kids)]

    print("Both lists use the same lookups. We rank customers by past acceptance")
    print("among similar shoppers, giving closer matches priority when rates tie.")
    print("Record numbers count customer rows from 1, excluding the CSV header.")
    print("The counts below are from past offers. They give an indication of interest.")
    shortlist("General campaign — contact these customers first", unseen, model, table)
    shortlist("Family campaign — contact these households with a child or teen first",
              families, model, table)


if __name__ == "__main__":
    main()
