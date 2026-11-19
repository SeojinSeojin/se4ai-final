"""Rank customers for outreach with a small historical response budget."""

from pathlib import Path
import random

import ezr


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
LOOKUP_BUDGET = 50
SHORTLIST_SIZE = 10


def load_customers():
    source = ezr.csv(str(DATA))
    header = next(source)
    response_at = header.index("RESPONSE+")
    kids_at = header.index("KIDHOME")

    # Keep response as the only goal. Use the file's ordinary predictors,
    # excluding the campaign aggregate whose timing is unspecified.
    names = [
        name + "X"
        if at != response_at and (name.endswith(("+", "-", "!")) or
                                  name == "ACCEPTEDCMPOVERALL")
        else name
        for at, name in enumerate(header)
    ]
    rows, responses = [], {}
    for line, row in enumerate(source, start=2):
        response = row[response_at]
        if response != "?":
            responses[line] = response
        row[response_at] = "?"
        rows.append([*row, line])
    return ezr.Tbl([names + ["SourceLineX"], *rows]), responses, response_at, kids_at


def print_shortlist(title, candidates, score):
    ranked = sorted(candidates, key=lambda row: (-score(row)[0], row[-1]))
    print(f"\n{title} ({len(ranked):,} eligible)")
    print("  Contact first, in this order:")
    print("  CSV line numbers below count the header as line 1.")
    for row in ranked[:SHORTLIST_SIZE]:
        _, positives, total = score(row)
        print(f"  Line {row[-1]:>4}   {positives:>2} of {total:>2} similar "
              "customers responded in the sample")
    if not ranked:
        print("  No eligible customers.")


def main():
    customers, responses, response_at, kids_at = load_customers()
    history_count = len(responses)
    looked_up = set()

    def lookup(row):
        line = row[-1]
        looked_up.add(line)
        labeled = row.copy()
        labeled[response_at] = responses[line]
        return labeled

    # Begin with a random sample, then use customer profiles to guide lookups.
    random.seed(42)
    ezr.the.Start = 16
    ezr.the.Few = 256
    ezr.the.Leaf = 8
    history = ezr.clone(customers, [row for row in customers.rows if row[-1] in responses])
    labeled = ezr.clone(customers, ezr.acquire(history, LOOKUP_BUDGET, lookup))
    tree = ezr.tree(labeled, labeled.rows)
    rates = {}
    for group in ezr.leafs(tree):
        total = len(group.rows)
        positives = sum(row[response_at] == 1 for row in group.rows)
        rates[id(group)] = (positives / total, positives, total)

    def score(row):
        return rates[id(ezr.leaf(tree, row))]

    prospects = [row for row in customers.rows if row[-1] not in looked_up]
    families = [row for row in prospects if row[kids_at] != "?" and row[kids_at] > 0]
    print(f"Used {len(looked_up)} of {history_count:,} available past responses "
          f"({len(looked_up) / history_count:.1%}) to rank both lists.")
    print("The lists cover customers whose past responses we did not look up.")
    print("Sample counts show how similar customers responded. Future response "
          "rates are unverified. Ties follow CSV order.")
    print_shortlist("General campaign", prospects, score)
    print_shortlist("Family campaign (at least one child recorded in KIDHOME)", families, score)


if __name__ == "__main__":
    main()
