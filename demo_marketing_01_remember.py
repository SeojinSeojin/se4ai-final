"""Summarize customer history for a small direct-marketing budget."""

from pathlib import Path
from random import Random

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
FIELDS = (
    *CHANNELS, "CUSTOMER_DAYS+", "COMPLAIN-", "RESPONSE+", "RECENCY", "MNTTOTAL",
)
CAMPAIGN_IDEAS = {
    (False, True): ("Recent light shoppers", "Mail an offer that encourages a second visit."),
    (False, False): ("Long-absent light shoppers", "Give these customers low priority for calls."),
    (True, True): ("Active regulars", "Try a loyalty offer or an early look at new wines."),
    (True, False): ("Long-absent regulars", "Reserve some calls for a win-back offer."),
}


def shortlist(customers):
    eligible = [
        row for row in customers.rows
        if row[4] == 0 and "?" not in (row[1], row[2])
    ]
    print("\nBest customers for a first contact list")
    print("I ranked customers with zero recorded complaints by purchase count and "
          "time as a customer, giving both equal weight. Past campaign response "
          "breaks ties.")
    print("Purchase counts add web, catalog and store orders. CSV record 1 is the "
          "first customer after the header.")
    print(f"{len(eligible):,} customers qualify. Here are the first {min(10, len(eligible))}.")
    print(f"{'CSV record':>10}  {'Purchases':>9}  {'Customer days':>13}  Past response")

    def priority(row):
        gap = ezr.dist(
            (1 - ezr.norm(customers.cols[at], row[at]) for at in (1, 2)), 2
        )
        return gap, row[5] != 1, row[0]

    for row in sorted(eligible, key=priority)[:10]:
        record, purchases, tenure, _, _, response, *_ = row
        label = {1: "Yes", 0: "No"}.get(response, "Unknown")
        print(f"{record:10}  {purchases:9}  {tenure:13}  {label}")


def cluster(points, count=4):
    """Assign normalized shopping profiles to their nearest mean."""
    random = Random(42)
    best_groups = None
    best_error = float("inf")
    for _ in range(8):
        centers = random.sample(points, count)
        previous = None
        for _ in range(100):
            groups = [[] for _ in centers]
            for index, point in enumerate(points):
                nearest = min(range(count), key=lambda i: ezr.dist(
                    (a - b for a, b in zip(point, centers[i])), len(point)
                ))
                groups[nearest].append(index)
            if groups == previous:
                break
            previous = groups
            centers = [
                tuple(sum(points[i][j] for i in group) / len(group)
                      for j in range(len(points[0]))) if group else center
                for group, center in zip(groups, centers)
            ]
        if all(groups):
            error = sum(
                (a - b) ** 2
                for group, center in zip(groups, centers)
                for index in group for a, b in zip(points[index], center)
            )
            if error < best_error:
                best_groups, best_error = groups, error
    return best_groups


def segments(customers):
    print("\nCustomer types for campaign planning")
    complete = [
        row for row in customers.rows
        if "?" not in (row[1], row[3], row[6], row[7])
    ]
    if len(complete) < 4:
        print("Too few complete shopping profiles to form four groups.")
        return
    points = [
        tuple(ezr.norm(customers.cols[at], row[at]) for at in (1, 3, 6, 7))
        for row in complete
    ]
    groups = cluster(points)
    if groups is None:
        print("The shopping profiles did not form four distinct groups.")
        return
    print("Four groups based on purchase count, days since last purchase, recorded "
          "spend and share of purchases made online.")
    profiles = [
        ezr.clone(customers, [complete[i] for i in group])
        for group in groups
    ]
    profiles.sort(key=lambda group: group.cols[1].mu)
    print("The figures below are group averages. Response rates use known responses.")
    for group in profiles:
        purchases, recency, spend, web_share = (
            ezr.mid(group.cols[at]) for at in (1, 3, 6, 7)
        )
        frequent = purchases >= ezr.mid(customers.cols[1])
        recent = recency <= ezr.mid(customers.cols[3])
        name, idea = CAMPAIGN_IDEAS[frequent, recent]
        response = group.cols[5]
        response_rate = f"{ezr.mid(response):.1%}" if response.n else "Unknown"
        print(f"\n{name} ({len(group.rows):,} customers)")
        print(f"  {purchases:.1f} purchases | "
              f"{recency:4.0f} days since last purchase | {spend:,.0f} spent | "
              f"{web_share:.0%} online | "
              f"{response_rate} past campaign response")
        print(f"  {idea}")
    missing = len(customers.rows) - len(complete)
    if missing:
        print(f"  {missing:,} customers had incomplete shopping profiles.")
    print("\nTime as a customer and past campaign response describe customer history. "
          "Future retention and response are unknown.")


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    indices = [header.index(name) for name in FIELDS]
    rows = []
    for record, raw in enumerate(source, start=1):
        web, catalog, store, tenure, complaint, response, recency, spend = (
            raw[index] for index in indices
        )
        orders = (web, catalog, store)
        purchases = "?" if "?" in orders else sum(orders)
        web_share = "?" if purchases == "?" else web / purchases if purchases else 0
        rows.append([record, purchases, tenure, recency, complaint, response, spend, web_share])
    customers = ezr.Tbl([
        ["RecordX", "Purchases", "CustomerDays", "DaysSincePurchase", "Complaint",
         "Response", "Spend", "WebShare"],
        *rows,
    ])
    print(f"Customer marketing report for Sam | {len(rows):,} customers")
    shortlist(customers)
    segments(customers)


if __name__ == "__main__":
    main()
