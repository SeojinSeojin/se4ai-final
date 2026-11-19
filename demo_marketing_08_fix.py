"""Find the closest observed shopper with the behavior Sam is looking for."""

from statistics import median

import ezr
from demo_marketing_01_remember import (
    LINE, NAMES, PURCHASES, RECENCY, RESPONSE, TENURE, load_customers,
)
from demo_marketing_06_justify import WINE


DEALS = NAMES.index("Deal purchases")
LAPSED_DAYS = 60
MATCH_FIELDS = {
    RECENCY: "days since last purchase",
    PURCHASES: "total purchases",
    WINE: "wine spend (recorded amount)",
    TENURE: "days as a customer",
}


def profile_key(row):
    return tuple(value for at, value in enumerate(row) if at not in (RESPONSE, LINE))


def describe_matches(table, customers, peers):
    if not customers or not peers:
        print("  There are too few complete records to make this comparison.")
        return None

    def distance(pair):
        return ezr.xdist(table, *pair)

    candidates = [(peer, profile_key(peer)) for peer in peers]
    pairs = []
    for row in customers:
        key = profile_key(row)
        peer = min((peer for peer, peer_key in candidates if key != peer_key),
                   key=lambda peer: distance((row, peer)), default=None)
        if peer is not None:
            pairs.append((row, peer))
    if not pairs:
        print("  No distinct profiles were available for comparison.")
        return None
    print(f"  Matched {len(pairs):,} shoppers to their closest peers from "
          f"{len(peers):,} eligible records. A peer can match more than one shopper.")
    closest = min(pairs, key=distance)
    row, peer = closest
    print(f"  Closest example, CSV line {row[LINE]:,} compared with line {peer[LINE]:,}.")
    for at, label in MATCH_FIELDS.items():
        typical_gap = median(abs(a[at] - b[at]) for a, b in pairs)
        print(f"    {label.capitalize()} | {row[at]:,g} vs {peer[at]:,g} in this pair "
              f"| typical gap across matches {typical_gap:,g}")
    return closest


def main():
    table = ezr.Tbl(load_customers())
    table.x = [table.cols[at] for at in MATCH_FIELDS]
    rows = [row for row in table.rows if all(row[at] != "?" for at in MATCH_FIELDS)]
    print("Each comparison uses the most similar shoppers by time since last purchase, "
          "total purchases, wine spend and time as a customer. Each measure is put "
          "on the same scale. The export has no customer IDs, so identical "
          "profiles in the fields we loaded are skipped as possible duplicate records.")

    print("\nHow different are shoppers who still respond after more than 60 days?")
    lapsed = [row for row in rows if row[RECENCY] > LAPSED_DAYS]
    declined = [row for row in lapsed if row[RESPONSE] == 0]
    responded = [row for row in lapsed if row[RESPONSE] == 1]
    if responded or declined:
        print(f"  {len(responded):,} of {len(responded) + len(declined):,} records "
              "with a known response show last-campaign acceptance among shoppers "
              "who went more than 60 days without a purchase.")
    describe_matches(table, declined, responded)

    print("\nHow different are shoppers who mostly pay full price?")
    print("  Mostly means more than half of recorded online, catalog and store "
          "purchases. Purchases without a recorded deal count as full price.")
    shoppers = [row for row in rows if row[DEALS] != "?"
                and row[PURCHASES] > 0 and 0 <= row[DEALS] <= row[PURCHASES]]
    discount = [row for row in shoppers if 2 * row[DEALS] > row[PURCHASES]]
    full_price = [row for row in shoppers if 2 * row[DEALS] < row[PURCHASES]]
    closest = describe_matches(table, discount, full_price)
    if closest:
        row, peer = closest
        print(f"  In that pair, deal purchases were {row[DEALS]} of "
              f"{row[PURCHASES]} versus {peer[DEALS]} of {peer[PURCHASES]}.")

    print("\nThese comparisons describe past shoppers. They show how small the "
          "observed differences can be, while the effect of a call, mailing or "
          "price change would need to be measured separately.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
