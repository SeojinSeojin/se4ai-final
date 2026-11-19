"""Explain which customers to contact using comparable customer records."""

from heapq import nsmallest
from random import Random
from statistics import median

import ezr
from demo_marketing_01_remember import (
    LINE, NAMES, PURCHASES, RECENCY, RESPONSE, TENURE, load_customers,
)
from demo_marketing_02_guess import NEIGHBORS
from demo_marketing_04_flow import RESPONSE_FLOOR


WINE = NAMES.index("Wine spend")
MATCH_FIELDS = (WINE, PURCHASES, RECENCY)
OUTCOMES = (RESPONSE, PURCHASES, TENURE)


def shopping(row):
    return (f"wine spend {row[WINE]:,}, {row[PURCHASES]} purchases, "
            f"{row[RECENCY]} days since last purchase")


def main():
    records = load_customers()
    names, rows = next(records), list(records)
    examples = Random(1).sample(rows, 10)
    example_lines = {row[LINE] for row in examples}
    history = ezr.Tbl([names])
    for row in rows:
        if (row[LINE] not in example_lines and row[RESPONSE] in (0, 1)
                and all(row[at] != "?" for at in (*MATCH_FIELDS, TENURE))):
            ezr.addRow(history, row)
    history.x = [history.cols[at] for at in MATCH_FIELDS]
    purchase_floor = median(row[PURCHASES] for row in history.rows)
    tenure_floor = median(row[TENURE] for row in history.rows)

    print("Who should get a call or mailing, and why?")
    print(f"  These 10 example customers are held out of the {len(history.rows):,} "
          "records used for comparison. CSV line numbers identify customers in this export.")
    print(f"  I match each customer to the {NEIGHBORS} closest shoppers by wine spend, "
          "total online, catalog and store purchases, and days since last purchase.")
    print(f"  Contact if at least {RESPONSE_FLOOR:.0%} accepted the last campaign and "
          f"the group averaged at least {purchase_floor:g} purchases and {tenure_floor:,g} "
          "days as a customer. The last two targets are the middle values in the comparison records.")
    print("  Past purchases, campaign acceptance and time as a customer are clues "
          "about future buying, response and retention.")

    for row in sorted(examples, key=lambda row: row[LINE]):
        line = row[LINE]
        if any(row[at] == "?" for at in MATCH_FIELDS):
            print(f"\n  Line {line:,} — Skip paid outreach for now. "
                  "Some shopping details needed to find similar customers are missing.")
            continue

        peers = nsmallest(NEIGHBORS, history.rows, key=lambda peer: ezr.xdist(history, row, peer))
        accepted = sum(peer[RESPONSE] for peer in peers)
        rate, purchases, tenure = (
            ezr.mid(ezr.adds(peer[at] for peer in peers)) for at in OUTCOMES
        )
        reasons = []
        if accepted < RESPONSE_FLOOR * len(peers):
            reasons.append(f"{accepted} of {len(peers)} similar customers accepted "
                           f"the last campaign ({rate:.0%} versus the {RESPONSE_FLOOR:.0%} target)")
        if purchases < purchase_floor:
            reasons.append(f"similar shoppers averaged {purchases:.1f} purchases "
                           f"versus the {purchase_floor:g} target")
        if tenure < tenure_floor:
            reasons.append(f"similar shoppers averaged {tenure:,.1f} days as customers "
                           f"versus the {tenure_floor:,g}-day target")
        if reasons:
            print(f"\n  Line {line:,} — Skip paid outreach.")
            for reason in reasons:
                print(f"    {reason.capitalize()}.")
            continue

        print(f"\n  Line {line:,} — Contact. {accepted} of {len(peers)} similar shoppers "
              f"accepted ({rate:.0%}). They averaged {purchases:.1f} purchases and "
              f"{tenure:,.1f} days as customers.")
        print(f"    This customer's shopping history shows {shopping(row)}.")
        print("    Here are the five closest matches.")
        for peer in peers[:5]:
            response = "accepted" if peer[RESPONSE] else "did not accept"
            print(f"    Line {peer[LINE]:,} {response} the last campaign ({shopping(peer)}).")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
