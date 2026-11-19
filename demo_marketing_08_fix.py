"""Find the closest historical comparisons for Sam's two customer groups."""

from statistics import median

import ezr
from demo_marketing_01_remember import PURCHASE_CHANNELS
from demo_marketing_02_guess import CAMPAIGN_FEATURES, RESPONSE, fit


RECENCY = "RECENCY"
DEALS = "NUMDEALSPURCHASES+"
LAPSED_DAYS = 60


def closest_matches(names, rows, customers, peers, features):
    if not customers or not peers:
        print("  There are too few usable records to make this comparison.")
        return []

    model = fit(names, rows, features, ())
    pairs = []
    for customer in customers:
        distance, peer = min(
            (ezr.xdist(model, model.rows[customer], model.rows[peer]), peer)
            for peer in peers
        )
        pairs.append((distance, customer, peer))

    print(f"  Matched {len(customers):,} customers to their closest shoppers "
          f"from {len(peers):,} comparison records.")
    return pairs


def main():
    source = ezr.csv("data/Marketing_Analytics.csv")
    names = next(source)
    rows = list(source)
    recency, response, deals, *channels = [
        names.index(name) for name in (RECENCY, RESPONSE, DEALS, *PURCHASE_CHANNELS)
    ]
    print("CSV record 1 is the first customer after the header.")

    print("\nWhat differs between lapsed customers and similar shoppers who still respond?")
    lapsed = [i for i, row in enumerate(rows)
              if row[recency] != "?" and row[recency] > LAPSED_DAYS]
    print(f"  Lapsed means more than {LAPSED_DAYS} days since the last purchase. "
          "Both groups are lapsed.")
    pairs = closest_matches(
        names, rows,
        [i for i in lapsed if rows[i][response] == 0],
        [i for i in lapsed if rows[i][response] == 1],
        [name for name in CAMPAIGN_FEATURES if name != RECENCY],
    )
    if pairs:
        _, customer, peer = min(pairs)
        print(f"  Closest pair. Record {customer + 1:,} went {rows[customer][recency]} days "
              f"without buying and did not respond. Record {peer + 1:,} went "
              f"{rows[peer][recency]} days without buying and responded.")
        gap = median(abs(rows[a][recency] - rows[b][recency]) for _, a, b in pairs)
        print(f"  Across the matches, the median gap in time since last purchase was {gap:g} days.")

    print("\nWhat differs between deal shoppers and similar shoppers who mostly pay full price?")
    shares = {}
    totals = {}
    for i, row in enumerate(rows):
        counts = [row[at] for at in channels]
        if "?" in counts or row[deals] == "?":
            continue
        total = sum(counts)
        if total > 0 and 0 <= row[deals] <= total:
            totals[i] = total
            shares[i] = row[deals] / total

    print("  A majority means more than half of recorded web, catalog and store purchases. "
          "Purchases without a recorded deal count as full price.")
    pairs = closest_matches(
        names, rows,
        [i for i, share in shares.items() if share > 0.5],
        [i for i, share in shares.items() if share < 0.5],
        CAMPAIGN_FEATURES,
    )
    if pairs:
        _, customer, peer = min(pairs)
        print("  Closest pair by shopping and household profile")
        for i in (customer, peer):
            print(f"    Record {i + 1:,} used a deal on {rows[i][deals]} of "
                  f"{totals[i]} purchases ({shares[i]:.0%}).")
        gaps = [100 * (shares[a] - shares[b]) for _, a, b in pairs]
        print(f"  Across the matches, the smallest gap in deal use was {min(gaps):.1f} "
              f"percentage points. The median gap was {median(gaps):.1f} points.")

    print("\nMatches use household details, spending and earlier campaign replies. "
          "The price comparison also uses days since the last purchase. "
          "These comparisons describe past behavior and do not establish what would change it.")


if __name__ == "__main__":
    main()
