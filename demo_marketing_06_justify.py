"""Explain a grocery campaign shortlist using historical customer records."""

from pathlib import Path
from random import Random
from statistics import mean

import ezr


# Use recorded shopping habits to find peers. Keep campaign outcomes and
# demographics out of the similarity calculation.
PROFILE = {
    "RECENCY": "days since last purchase",
    "MNTWINES": "wine spending",
    "MNTREGULARPRODS": "regular product spending",
}
PURCHASES = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
RESPONSE = "RESPONSE+"
TENURE = "CUSTOMER_DAYS+"
NEIGHBORS = 25
EXAMPLES = 3


def profile_text(row, columns):
    return ", ".join(
        f"{label} {row[columns[name]]}" if row[columns[name]] != "?"
        else f"{label} unknown"
        for name, label in PROFILE.items()
    )


def main():
    source = ezr.csv(str(Path(__file__).with_name("data") / "Marketing_Analytics.csv"))
    header = next(source)
    columns = {name: at for at, name in enumerate(header)}
    unique = {}
    for number, row in enumerate(source, start=1):
        unique.setdefault(tuple(row), (number, row))
    records = list(unique.values())
    Random(42).shuffle(records)
    candidates, history = records[:20], records[20:]

    # A projected header lets ezr apply the original numeric and goal conventions.
    names = [name if name in PROFILE or name.endswith(("+", "-")) else name + "X"
             for name in header]
    reference = ezr.Tbl([names, *(row for _, row in history)])
    response_at = columns[RESPONSE]
    labeled = [(number, row) for number, row in history if row[response_at] in (0, 1)]
    baseline = mean(row[response_at] for _, row in labeled)

    def assess(record):
        number, row = record
        peers = sorted(labeled, key=lambda peer: ezr.xdist(reference, row, peer[1]))[
            :NEIGHBORS
        ]
        responses = sum(peer[response_at] for _, peer in peers)
        # Use all available MOOT goals to break ties in historical response.
        goal_gaps = [
            abs(ezr.norm(col, peer[col.at]) - col.goal)
            for _, peer in peers
            for col in reference.y
            if col.txt != RESPONSE and peer[col.at] != "?"
        ]
        return responses, mean(goal_gaps), number, row, peers

    ranked = sorted(map(assess, candidates), key=lambda item: (-item[0], item[1], item[2]))

    print("Mail and phone shortlist")
    print(f"Demonstration on {len(candidates)} customer records. Each is compared with "
          f"its {NEIGHBORS} closest customers from a separate history pool.")
    print("Similarity uses days since last purchase, wine spending and regular product "
          "spending. Record numbers count data rows after the header.")
    print("Identical records are counted once.")
    print(f"In the history pool, {baseline:.0%} responded. We prioritize response among "
          "similar customers and break ties using the other marked goals, including "
          "purchases, tenure and complaints.")
    print("Tenure measures time already spent as a customer. The data gives no future "
          "retention outcome or separate response rates for mail and phone.")

    print("\nContact first")
    for responses, _, number, row, peers in ranked[:EXAMPLES]:
        print(f"  Record {number} ({profile_text(row, columns)})")
        print(f"    {responses} of {len(peers)} similar customers responded. "
              "Here are the five closest:")
        for peer_number, peer in peers[:5]:
            outcome = "responded" if peer[response_at] else "did not respond"
            print(f"    Record {peer_number} ({profile_text(peer, columns)}) — {outcome}")

    print("\nSkip on this budget")
    for responses, _, number, row, peers in reversed(ranked[-EXAMPLES:]):
        print(f"  Record {number} ({profile_text(row, columns)})")
        print(f"    {responses} of {len(peers)} customers with similar shopping habits "
              f"responded ({responses / len(peers):.0%}, versus {baseline:.0%} "
              "in the history pool).")
        purchases = [sum(peer[columns[name]] for name in PURCHASES)
                     for _, peer in peers
                     if all(peer[columns[name]] != "?" for name in PURCHASES)]
        tenure = [peer[columns[TENURE]] for _, peer in peers
                  if peer[columns[TENURE]] != "?"]
        if purchases and tenure:
            print(f"    Similar customers averaged {mean(purchases):.1f} purchases "
                  f"across web, catalog and stores and {mean(tenure):,.0f} days "
                  "as customers. Their response record puts this customer low "
                  "on the contact list.")

    print(f"\nThe other {len(ranked) - 2 * EXAMPLES} candidates fall between these examples.")


if __name__ == "__main__":
    main()
