"""Shortlist outreach prospects with a small budget for response lookups."""

from itertools import chain
import random

import ezr
from demo_marketing_01_remember import DATA
from demo_marketing_02_guess import CAMPAIGN


LOOKUP_BUDGET = 50
SHORTLIST_SIZE = 10
HOUSEHOLD = tuple(CAMPAIGN.index(name) for name in ("KIDHOME", "TEENHOME"))


def show_shortlist(heading, ranked, evidence):
    print(f"\n{heading}")
    print("  CSV line   Young children   Teens   Similar customers who responded")
    for row in ranked[:SHORTLIST_SIZE]:
        yes, total = evidence[row[-1]]
        kids, teens = (row[at] for at in HOUSEHOLD)
        print(f"  {row[-1]:8d}   {kids:14}   {teens:5}   "
              f"{yes} of {total} ({yes / total:.0%})")


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    columns = {name.rstrip("+-"): at for at, name in enumerate(names)}
    inputs = [columns[name] for name in CAMPAIGN]
    response_at = columns["RESPONSE"]
    target = len(inputs)
    lookups = {}
    records = {}
    for line, row in enumerate(source, start=2):
        # Keep outcomes separate and collapse duplicate records without using them.
        records.setdefault(tuple(row[:response_at] + row[response_at + 1:]),
                           [*(row[at] for at in inputs), "?", line])
        lookups[line] = row

    pool = ezr.Tbl(chain([list(CAMPAIGN) + ["RESPONSE+", "LineX"]], records.values()))
    checked = set()

    def reveal(row):
        line = row[-1]
        checked.add(line)
        return [*row[:target], lookups[line][response_at], line]

    random.seed(42)
    labeled = ezr.acquire(pool, cap=LOOKUP_BUDGET, label=reveal)
    training = ezr.clone(pool, [row for row in labeled if row[target] != "?"])
    model = ezr.tree(training, training.rows)
    prospects = [row for row in pool.rows if row[-1] not in checked]
    evidence = {}
    for row in prospects:
        group = ezr.leaf(model, row).rows
        evidence[row[-1]] = sum(past[target] == 1 for past in group), len(group)

    def priority(row):
        yes, total = evidence[row[-1]]
        return -yes / total, -total, row[-1]

    ranked = sorted(prospects, key=priority)
    families = [row for row in ranked
                if any(row[at] != "?" and row[at] > 0 for at in HOUSEHOLD)]

    print(f"Looked up {len(checked):,} past responses across {len(pool.rows):,} customer records.")
    print(f"Ranked the other {len(prospects):,} customers using shopping, household and campaign history.")
    print("  The percentages show how often similar customers in the lookup sample responded.")
    print("  Ties favor more matches, then earlier CSV lines. Rates are estimates for outreach.")
    show_shortlist("Who should we contact first?", ranked, evidence)
    show_shortlist("Who should we contact for the family campaign?", families, evidence)


if __name__ == "__main__":
    main()
