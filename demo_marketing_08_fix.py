"""Compare lapsed and discount-heavy shoppers with their closest peers."""

from statistics import median

from demo_marketing_01_remember import (
    FEATURES, RESPONSE, load_customers, purchases,
)
from demo_marketing_02_guess import similar_customers


RECENCY = "RECENCY"
DEALS = "NUMDEALSPURCHASES+"
LAPSED_DAYS = 60


def compare(title, shoppers, peers, features, field, value, fmt, unit, rows):
    print(f"\n{title}")
    matches = similar_customers(peers, shoppers, features, field, neighbors=2)
    pairs = [
        (shopper, peer)
        for shopper, neighbors in zip(shoppers, matches)
        if (peer := next((peer for peer in neighbors if peer is not shopper), None))
        is not None
    ]
    if not pairs:
        print("There were no comparable customer pairs.")
        return

    def gap(pair):
        return abs(value(pair[0]) - value(pair[1]))

    shopper, peer = closest = min(pairs, key=gap)
    typical = median(map(gap, pairs))
    print(f"Matched {len(pairs):,} shoppers to their closest eligible peers.")
    print(f"Smallest gap among those matches: {gap(closest):{fmt}} {unit}.")
    print(f"  Shopper (CSV row {rows[id(shopper)]}): {value(shopper):{fmt}}.")
    print(f"  Peer (CSV row {rows[id(peer)]}): {value(peer):{fmt}}.")
    print(f"The median gap across all matches was {typical:{fmt}} {unit}.")


def main():
    customers = load_customers()
    rows = {id(customer): row for row, customer in enumerate(customers, 1)}
    print("CSV row 1 is the first customer after the header.")
    print("Peers are matched on purchases by channel, total spending and time as a customer.")

    recent_records = [c for c in customers if c[RECENCY] is not None]
    compare(
        "1. Days since last purchase for lapsed shoppers and campaign responders",
        [c for c in recent_records if c[RECENCY] > LAPSED_DAYS],
        [c for c in recent_records if c[RESPONSE] == 1],
        tuple(field for field in FEATURES if field != RECENCY),
        RESPONSE, lambda c: c[RECENCY], ".0f", "days", rows,
    )
    print("Lapsed means over 60 days. A peer who responded can also be lapsed.")

    shares = {}
    for customer in customers:
        total = purchases(customer)
        deals = customer[DEALS]
        if total and deals is not None and 0 <= deals <= total:
            shares[id(customer)] = deals / total

    compare(
        "2. Discounted share of purchases for discount-heavy and mostly full-price shoppers",
        [c for c in customers if shares.get(id(c), 0.5) > 0.5],
        [c for c in customers if shares.get(id(c), 0.5) < 0.5],
        FEATURES, DEALS, lambda c: 100 * shares[id(c)], ".1f",
        "percentage points", rows,
    )
    print("This comparison also matches on days since the last purchase.")
    print("Discounted share is deal purchases divided by purchases across all three channels.")
    print("Exactly half, missing counts, zero purchases and inconsistent counts are excluded.")

    print("\nThese are observed differences. The data do not show what would make a shopper respond or pay full price.")


if __name__ == "__main__":
    main()
