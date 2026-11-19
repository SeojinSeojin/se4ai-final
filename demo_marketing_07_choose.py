"""Prioritize campaign contacts with a small response lookup budget."""

from itertools import chain
from pathlib import Path
from random import seed

import ezr
from demo_marketing_02_guess import HISTORY, SIGNUP
from demo_marketing_04_flow import TARGET


LOOKUP_BUDGET = 50
SHORTLIST = 10


def show_contacts(title, ranked, scores):
    print(f"\n{title}")
    print(f"Start with these {min(SHORTLIST, len(ranked))} of "
          f"{len(ranked):,} eligible customers, in priority order.")
    print("Data record | Similar customers who said yes")
    for number, row in ranked[:SHORTLIST]:
        yes, total = scores(row)
        print(f"{number:>11,} | {yes} of {total} ({yes / total:.0%})")


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    source = ezr.csv(str(path))
    names = next(source)
    features = SIGNUP + HISTORY
    inputs = [names.index(name) for name in features]
    response = names.index(TARGET)
    header = [name.rstrip("+-") for name in features] + [TARGET]

    history = dict(enumerate(source, start=1))
    # Keep responses masked in the acquisition and ranking inputs.
    records = [(number, [row[i] for i in inputs] + ["?"])
               for number, row in history.items()]
    numbers = {id(row): number for number, row in records}
    looked_up = set()

    def lookup(row):
        number = numbers[id(row)]
        looked_up.add(number)
        return row[:-1] + [history[number][response]]

    pool = ezr.Tbl(chain([header], (row for number, row in records
                                  if history[number][response] != "?")))
    seed(42)
    labeled = ezr.clone(pool, ezr.acquire(pool, LOOKUP_BUDGET, lookup))
    tree = ezr.tree(labeled, labeled.rows)

    def scores(row):
        matches = ezr.leaf(tree, row).rows
        return sum(match[-1] == 1 for match in matches), len(matches)

    def priority(record):
        number, row = record
        yes, total = scores(row)
        return -yes / total, number

    ranked = sorted((item for item in records if item[0] not in looked_up),
                    key=priority)
    children = [features.index(name) for name in SIGNUP[1:3]]
    families = [(number, row) for number, row in ranked
                if any(row[i] != "?" and row[i] > 0 for i in children)]

    print(f"Used {len(looked_up)} past campaign answers from "
          f"{len(records):,} customer records. After a random start, we looked "
          "up customers whose profiles resembled earlier yes responses.")
    print("We ranked customers whose answers we did not look up by the yes "
          "rate in their group, using household details and shopping history. "
          "These rates describe the past answers we checked. "
          "Ties are ordered by data record number, counting from 1 after the header.")
    show_contacts("Who should get the first calls or mailings?", ranked, scores)
    show_contacts("Who should get the family campaign?", families, scores)
    print("The family list requires at least one child or teenager recorded "
          "at home and uses the same response lookups.")


if __name__ == "__main__":
    main()
