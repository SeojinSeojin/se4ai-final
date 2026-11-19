"""Choose outreach candidates with a limited number of past-response lookups."""

import random
from pathlib import Path

import ezr
from demo_marketing_01_remember import FEATURES


BUDGET = 50
CONTACTS = 10


def main():
    source = ezr.csv(str(Path(__file__).with_name("data") / "Marketing_Analytics.csv"))
    columns = {name: at for at, name in enumerate(next(source))}
    feature_names = ["KIDHOME", "RECENCY", *FEATURES]
    feature_columns = [columns[name] for name in feature_names]
    response_at = columns["RESPONSE+"]
    history = {}
    table = ezr.Tbl([[*feature_names, "CSV lineX", "RESPONSE+"]])
    for line, record in enumerate(source, start=2):
        history[line] = record
        ezr.addRow(table, [*(record[at] for at in feature_columns), line, "?"])

    looked_up = set()

    def label(row):
        line = row[-2]
        looked_up.add(line)
        return [*row[:-1], history[line][response_at]]

    def has_kids(row):
        return row[0] != "?" and row[0] > 0

    random.seed(1)
    labeled = []
    # Reserve half the lookups for the audience of the family campaign.
    for family in (True, False):
        pool = ezr.clone(table, [row for row in table.rows if has_kids(row) == family])
        labeled.extend(ezr.acquire(pool, BUDGET // 2, label))
    training = ezr.clone(table, labeled)
    tree = ezr.tree(training, training.rows)
    rates = {
        id(leaf): (sum(row[-1] for row in leaf.rows), len(leaf.rows))
        for leaf in ezr.leafs(tree)
    }

    candidates = []
    for row in table.rows:
        if row[-2] not in looked_up:
            accepted, total = rates[id(ezr.leaf(tree, row))]
            candidates.append((row, accepted, total))
    candidates.sort(key=lambda item: (
        -item[1] / item[2], item[0][1] == "?", item[0][1], item[0][-2]
    ))

    print(f"Looked up {len(looked_up)} past responses out of {len(table.rows):,} "
          "customer records, with half of the lookups reserved for customers with kids.")
    print("The lists rank customers whose past response was left unopened, using "
          "acceptance among sampled customers with similar profiles.")
    print("When estimates tie, customers who bought more recently come first. "
          "The line numbers identify records in the CSV export.")

    for heading, family_only in (
        ("Who should get the first calls or mailings?", False),
        ("Who should get the family campaign?", True),
    ):
        print(f"\n{heading}")
        eligible = [item for item in candidates if not family_only or has_kids(item[0])]
        for row, accepted, total in eligible[:CONTACTS]:
            kids = f" | kids at home {row[0]}" if family_only else ""
            print(f"  Line {row[-2]:>4}{kids} | "
                  f"{accepted} of {total} in their profile accepted the last campaign")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
