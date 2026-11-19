"""Find the closest historical comparisons for two customer groups."""

from itertools import chain
from statistics import median

import ezr
from demo_marketing_01_remember import purchases
from demo_marketing_02_guess import CHANNELS, DATA, PROFILE, nearest
from demo_marketing_04_flow import RESPONSE


DEALS = "NUMDEALSPURCHASES+"
RECENCY = "RECENCY"
CHANNEL_COUNTS = tuple(column for _, column in CHANNELS)
LABELS = (
    "income", "age", "kids at home", "teens at home",
    "store orders", "online orders", "catalog orders",
)


def match(customers, peers, fields):
    def project(row):
        return [*(row[field] for field in fields), row]

    reference = ezr.Tbl(chain(
        [[*(field.rstrip("+-") for field in fields), "RecordX"]],
        map(project, chain(customers, peers)),
    ))
    candidates = ezr.o(x=reference.x, rows=list(map(project, peers)))
    pairs = []
    for customer in customers:
        query = project(customer)
        neighbors = nearest(candidates, query)
        if neighbors:
            peer = neighbors[0]
            available = ezr.o(x=[col for col in reference.x if query[col.at] != "?" and col.n])
            pairs.append((ezr.xdist(available, query, peer), customer, peer[-1]))
    return pairs


def closest(pairs, fields, measures):
    if not pairs:
        print("There were no customers with enough information for a comparison.")
        return

    _, customer, peer = min(pairs, key=lambda pair: pair[0])
    print(f"Matched {len(pairs):,} customers. The closest pair in the file is "
          f"CSV lines {customer['line']} and {peer['line']}.")
    values = ((customer[field], peer[field]) for field in fields)
    labels = (*LABELS, "days since last purchase")
    differences = [
        f"{label} {left} vs {right}"
        for label, (left, right) in zip(labels, values)
        if left != right or left == "?"
    ]
    if differences:
        print(f"  Matching details that differ or are missing: {', '.join(differences)}.")
    else:
        print("  Both have the same recorded values on every matching detail.")
    for label, measure, style in measures:
        print(f"  {label} in this pair: {measure(customer):{style}} vs "
              f"{measure(peer):{style}}.")


def main():
    source = ezr.csv(DATA)
    header = next(source)
    channel_positions = [header.index(field) for field in CHANNEL_COUNTS]
    rows = [
        dict(zip(header, row), line=line, orders=purchases(
            *(row[i] for i in channel_positions)
        ))
        for line, row in enumerate(source, start=2)
    ]
    fields = (*PROFILE, *CHANNEL_COUNTS)
    print("We compare age, income, children and teens at home, and orders by channel. "
          "The nearest match is the customer with the smallest combined gap "
          "after putting those measures on comparable scales.")

    print("\n1. Who still responds after more than two months without buying?")
    lapsed = [row for row in rows if row[RECENCY] != "?" and row[RECENCY] > 60]
    nonresponders = [row for row in lapsed if row[RESPONSE] == 0]
    responders = [row for row in lapsed if row[RESPONSE] == 1]
    print(f"Using more than 60 days, {len(responders):,} of {len(lapsed):,} lapsed "
          "customers responded to the last campaign.")
    print("Each lapsed nonresponder was compared with a lapsed responder. "
          "This comparison also uses days since their last purchase.")
    lapse_fields = (*fields, RECENCY)
    closest(match(nonresponders, responders, lapse_fields), lapse_fields, (
        ("Days since last purchase", lambda row: row[RECENCY], "g"),
        ("Responded to last campaign (0 = no, 1 = yes)", lambda row: row[RESPONSE], "g"),
    ))

    print("\n2. What separates mostly-discount shoppers from mostly-full-price shoppers?")
    valid = [row for row in rows
             if "?" not in (row[DEALS], row["orders"]) and 0 <= row[DEALS] <= row["orders"]
             and row["orders"] > 0]
    discount = [row for row in valid if 2 * row[DEALS] > row["orders"]]
    full_price = [row for row in valid if 2 * row[DEALS] < row["orders"]]
    print("We use deals as a share of all recorded orders and treat the remaining "
          "orders as full-price. Most means more than half, so even splits are left out. "
          f"Missing or inconsistent counts and zero orders exclude {len(rows) - len(valid)} records.")
    print(f"Compared {len(discount):,} mostly-discount shoppers with "
          f"{len(full_price):,} eligible mostly-full-price shoppers.")
    pairs = match(discount, full_price, fields)

    def deal_share(row):
        return row[DEALS] / row["orders"]

    closest(pairs, fields, (
        ("Orders bought on a deal", deal_share, ".1%"),
        ("Deal orders out of all orders", lambda row: f"{row[DEALS]} of {row['orders']}", ""),
    ))
    if pairs:
        gap = median(deal_share(customer) - deal_share(peer) for _, customer, peer in pairs)
        print(f"Across the matched pairs, the typical gap was {gap * 100:.1f} percentage points.")
    print("\nThese comparisons describe past shopping and campaign response. "
          "A campaign test would be needed to measure whether changing an offer changes behavior.")


if __name__ == "__main__":
    main()
