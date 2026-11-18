"""Build two outreach lists from a limited number of response lookups."""

import csv
import random
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
TRAIN_LOOKUPS = 50
CHECK_SIZE = 15
SHORTLIST_SIZE = 10
SEED = 42
EXCLUDED = {"Z_COSTCONTACT", "Z_REVENUE", "ACCEPTEDCMPOVERALL"}


def main():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        header = next(reader)
        records = {number: row for number, row in enumerate(reader, 1) if row}

    response_at = header.index("RESPONSE+")
    predictors = [
        (at, name.rstrip("+-"))
        for at, name in enumerate(header)
        if at != response_at and not name.endswith("X") and name not in EXCLUDED
    ]
    names = ["RecordX", "RESPONSE+", *(name for _, name in predictors)]
    kids_at = names.index("KIDHOME")
    rows = [
        [number, "?", *(ezr.atom(record[at]) for at, _ in predictors)]
        for number, record in records.items()
    ]
    looked_up = {}

    def label(row):
        number = row[0]
        if number not in looked_up:
            response = ezr.atom(records[number][response_at])
            if response not in (0, 1):
                raise ValueError(f"Record {number} needs a known 0 or 1 response.")
            looked_up[number] = response
        return [number, looked_up[number], *row[2:]]

    def has_kids(row):
        return row[kids_at] != "?" and row[kids_at] > 0

    random.seed(SEED)
    random.shuffle(rows)
    split = len(rows) * 3 // 4
    pool, holdout = rows[:split], rows[split:]
    ezr.the.Start = 16
    ezr.the.Few = len(pool)
    ezr.the.Leaf = 8
    training = ezr.Tbl([names, *pool])
    labeled = ezr.acquire(training, cap=TRAIN_LOOKUPS, label=label)
    score = ezr.ranker(ezr.clone(training, labeled))
    ranked_holdout = sorted(holdout, key=score)
    ranked_all = sorted(rows, key=score)

    campaigns = [
        ("General outreach", lambda row: True),
        ("Family campaign (at least one child in KIDHOME)", has_kids),
    ]
    checks = {}
    for title, eligible in campaigns:
        sample = [row for row in ranked_holdout if eligible(row)][:CHECK_SIZE]
        checks[title] = (sum(label(row)[1] for row in sample), len(sample))

    print("Customer outreach shortlists")
    print(
        f"Looked up {len(looked_up)} of {len(rows):,} past responses "
        f"({len(looked_up) / len(rows):.1%}). Used {len(labeled)} to build "
        f"the ranking and {len(looked_up) - len(labeled)} more to check it."
    )
    print("Record 1 is the first customer after the CSV header.")

    for title, eligible in campaigns:
        responders, checked = checks[title]
        shortlist = [
            str(row[0]) for row in ranked_all
            if eligible(row) and row[0] not in looked_up
        ][:SHORTLIST_SIZE]
        print(f"\n{title}")
        print(f"Contact these records first: {', '.join(shortlist)}")
        print(f"Among the top {checked} checked separately, {responders} responded.")

    print("\nThese small checks measure past campaign response. "
          "Response to the new campaign may differ.")


if __name__ == "__main__":
    main()
