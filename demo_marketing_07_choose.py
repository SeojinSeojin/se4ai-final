"""Shortlist likely responders using a shared budget for historical lookups."""

import ezr
from demo_marketing_02_guess import CHANNELS, DATA, PROFILE
from demo_marketing_04_flow import RESPONSE


SHORTLIST = 10


def show_shortlist(title, candidates, score):
    print(f"\n{title}")
    if not candidates:
        print("No eligible customers.")
        return
    ranked = sorted(candidates, key=lambda row: (-score(row)[0], row[-1]))
    for row in ranked[:SHORTLIST]:
        rate, count = score(row)
        print(f"  CSV line {row[-1]:>4} | {round(rate * count)} of {count} comparable "
              "customers responded last time")


def main():
    source = ezr.csv(DATA)
    header = next(source)
    inputs = (*PROFILE, "RECENCY", *(name for _, name in CHANNELS), "ACCEPTEDCMPOVERALL")
    positions = [header.index(name) for name in inputs]
    response_at = header.index(RESPONSE)
    children = [inputs.index(name) for name in ("KIDHOME", "TEENHOME")]
    table = ezr.Tbl([[*(name.rstrip("+-") for name in inputs), RESPONSE, "LineX"]])
    history = dict(enumerate(source, start=2))
    for line, row in history.items():
        ezr.addRow(table, [*(row[i] for i in positions), "?", line])

    looked_up = set()

    def lookup(row):
        line = row[-1]
        looked_up.add(line)
        return [*row[:-2], history[line][response_at], line]

    training = ezr.clone(table, ezr.acquire(table, cap=ezr.the.Stop, label=lookup))
    tree = ezr.tree(training, training.rows)
    rates = {
        id(group): (sum(row[-2] for row in group.rows) / len(group.rows), len(group.rows))
        for group in ezr.leafs(tree)
    }

    def score(row):
        return rates[id(ezr.leaf(tree, row))]

    candidates = [row for row in table.rows if row[-1] not in looked_up]
    families = [
        row for row in candidates
        if any(row[i] != "?" and row[i] > 0 for i in children)
    ]
    print(f"Used {len(looked_up):,} of {len(table.rows):,} past responses "
          f"({len(looked_up) / len(table.rows):.1%}) to build both contact lists.")
    print("We started with a few random lookups, then favored customers who resembled "
          "the best outcomes seen so far. We compared profiles, shopping history and "
          "earlier offer acceptances.")
    print("The lists cover customers whose response we left unread. Use the CSV line "
          "to find each record. Customers with equal scores are listed in file order.")
    show_shortlist("1. General campaign — first customers to contact", candidates, score)
    show_shortlist("2. Family campaign — first customers with a child or teen at home",
                   families, score)
    print("\nThese rates come from small groups in the last campaign. "
          "Use them to set contact priority and measure actual response to the new offer.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
