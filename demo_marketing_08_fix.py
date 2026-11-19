"""Compare each customer with their closest peer in the other group."""

from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PROFILE = {
    "AGE": "age",
    "INCOME": "income",
    "KIDHOME": "children at home",
    "TEENHOME": "teenagers at home",
    "CUSTOMER_DAYS": "days as a customer",
}


def match(table, customers, peers):
    """Find one nearest peer per customer. A peer may be reused."""
    pairs = []
    for customer in customers:
        distance, _, peer = min(
            (ezr.xdist(table, customer, peer), index, peer)
            for index, peer in enumerate(peers)
        )
        pairs.append((distance, customer, peer))
    return pairs


def report(table, customers, peers, describe_pair):
    if not customers or not peers:
        print("There are too few eligible customers to make this comparison.")
        return []

    pairs = match(table, customers, peers)
    distance, customer, peer = min(pairs, key=lambda pair: pair[0])
    differences = [
        f"{PROFILE[col.txt]} ({customer[col.at]} vs {peer[col.at]})"
        for col in table.x
        if customer[col.at] != peer[col.at]
    ]
    print(f"Matched {len(pairs):,} customers against {len(peers):,} eligible peers.")
    if differences:
        print("The closest pair differed in " + ", ".join(differences) + ".")
    elif distance == 0:
        print("The closest pair had the same values on all five profile measures.")
    else:
        print("The closest pair had matching recorded profile values, with some missing.")
    print(describe_pair(customer, peer))
    return pairs


def main():
    records = ezr.csv(str(DATA))
    names = next(records)
    # Mark only the comparison fields as inputs, even when the source
    # marks customer tenure as a goal.
    matching_header = [
        name.rstrip("+") if name.rstrip("+") in PROFILE else name + "X"
        for name in names
    ]
    table = ezr.Tbl([matching_header, *records])
    at = {name: index for index, name in enumerate(names)}
    recency = at["RECENCY"]
    response = at["RESPONSE+"]
    previous = at["ACCEPTEDCMPOVERALL"]
    deal = at["NUMDEALSPURCHASES+"]
    channels = [at[f"NUM{channel}PURCHASES+"] for channel in ("WEB", "CATALOG", "STORE")]

    print("Peers are matched on age, income, children and teenagers at home,")
    print("and how long they have been customers. Each measure has equal weight.")
    print()

    inactive = [
        row for row in table.rows if row[recency] != "?" and row[recency] > 60
    ]
    print("1. Customers who went more than 60 days without buying")
    pairs = report(
        table,
        [row for row in inactive if row[response] == 0],
        [row for row in inactive if row[response] == 1],
        lambda customer, peer: (
            f"They last bought {customer[recency]} and {peer[recency]} days ago, "
            "respectively. Only the peer responded to the latest campaign."
        ),
    )
    if pairs:
        gaps = [abs(customer[recency] - peer[recency]) for _, customer, peer in pairs]
        print(f"Across matches, the median gap in time since purchase was {median(gaps):g} days.")
        known = [
            (customer[previous] > 0, peer[previous] > 0)
            for _, customer, peer in pairs
            if customer[previous] != "?" and peer[previous] != "?"
        ]
        if known:
            customer_rate = sum(customer for customer, _ in known) / len(known)
            peer_rate = sum(peer for _, peer in known) / len(known)
            print(f"Previously accepted an offer: {customer_rate:.0%} of nonresponders "
                  f"and {peer_rate:.0%} of their matched responders.")

    def discount_share(row):
        counts = [row[index] for index in channels]
        if "?" in counts or row[deal] == "?":
            return None
        total = sum(counts)
        return row[deal] / total if total > 0 and 0 <= row[deal] <= total else None

    mostly_discount, mostly_full = [], []
    for row in table.rows:
        share = discount_share(row)
        if share is not None and share > 0.5:
            mostly_discount.append(row)
        elif share is not None and share < 0.5:
            mostly_full.append(row)

    print()
    print("2. Customers who usually buy on discount")
    print("Discount share is deal purchases divided by purchases across web, catalog,")
    print("and store. More than half means mostly discount. Less means mostly full price.")
    pairs = report(
        table,
        mostly_discount,
        mostly_full,
        lambda customer, peer: (
            f"In the closest pair, {discount_share(customer):.1%} and "
            f"{discount_share(peer):.1%} of purchases were on deal, respectively."
        ),
    )
    if pairs:
        gaps = [
            discount_share(customer) - discount_share(peer) for _, customer, peer in pairs
        ]
        print(f"Across matches, the median difference was {100 * median(gaps):.1f} percentage points.")


if __name__ == "__main__":
    main()
