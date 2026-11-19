"""Print a customer shortlist and four shopping segments for Sam."""

from math import dist
from pathlib import Path
from random import Random

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ("Web", "Catalog", "Store")
SEGMENT_COUNT = 4
SEGMENT_PLANS = (
    ("Light shoppers", "Use low-cost offers and save phone calls for stronger prospects."),
    ("Occasional shoppers due back", "Try a small win-back mailing before spending on calls."),
    ("Active regulars", "Prioritize this group for the next mailing and start calls with the shortlist."),
    ("Big spenders due back", "Test a wine-focused win-back mailing and reserve calls for top-ranked records."),
)


def customer_table(source):
    """Project the MOOT data onto measures used in the report."""
    names = (
        "Purchases+", "Tenure+", "Response+", "Complaints-",
        *CHANNELS, "Recency", "Wine", "Spend",
    )
    indexes = {col.txt.rstrip("+-"): col.at for col in source.cols.values()}
    rows = []
    for row in source.rows:
        web, catalog, store = (
            row[indexes[f"NUM{channel.upper()}PURCHASES"]] for channel in CHANNELS
        )
        channels = [web, catalog, store]
        purchases = "?" if "?" in channels else sum(channels)
        rows.append([purchases, *(row[indexes[name]] for name in
                      ("CUSTOMER_DAYS", "RESPONSE", "COMPLAIN")),
                     *channels, *(row[indexes[name]] for name in
                      ("RECENCY", "MNTWINES", "MNTTOTAL"))])
    return ezr.Tbl([names, *rows])


def shortlist(table):
    eligible = (
        (number, row) for number, row in enumerate(table.rows, 1)
        if row[3] == 0 and all(row[col.at] != "?" for col in table.y)
    )
    return sorted(eligible, key=lambda item: ezr.ydist(table, item[1]))[:10]


def segments(table):
    """Run seeded k-means on ezr-scaled shopping measures."""
    features = [col for col in table.x if col.txt != "Spend" and col.n]
    points = [
        tuple(0.5 if row[col.at] == "?" else ezr.norm(col, row[col.at])
              for col in features)
        for row in table.rows
    ]
    centers = Random(42).sample(list(dict.fromkeys(points)), SEGMENT_COUNT)
    groups = None
    for _ in range(100):
        assigned = [[] for _ in centers]
        for index, point in enumerate(points):
            closest = min(range(len(centers)), key=lambda i: dist(point, centers[i]))
            assigned[closest].append(index)
        if assigned == groups:
            break
        groups = assigned
        centers = [
            tuple(sum(points[i][j] for i in group) / len(group)
                  for j in range(len(features))) if group else center
            for group, center in zip(groups, centers)
        ]
    return groups


def average(profile, position, spec):
    col = profile.cols[position]
    return format(ezr.mid(col), spec) if col.n else "unknown"


def main():
    table = customer_table(ezr.Tbl(ezr.csv(str(DATA))))
    print(f"Customer contact plan | {len(table.rows):,} customer records")
    print("\n1. Who should we contact first?")
    print("Start with these customers. Each had zero recorded complaints.")
    print("The ranking gives equal weight to purchase count, time as a customer, "
          "and past campaign response after putting them on comparable scales.")
    print("Time as a customer is the loyalty measure. Records with missing "
          "ranking information are left off the shortlist.")
    print("Purchase counts add web, catalog, and store purchases. Deal purchases "
          "are left out of the sum because they can overlap with those channels.")
    print("Record numbers count data rows starting at 1, after the CSV header. "
          "The file has no customer IDs.")
    for rank, (number, row) in enumerate(shortlist(table), 1):
        purchases, tenure, response, _ = row[:4]
        print(f"  {rank:2}. Record {number:4} | {purchases:2} purchases | "
              f"{tenure:,} days as a customer | past campaign response "
              f"{'yes' if response == 1 else 'no'}")

    print("\n2. What kinds of customers do we have?")
    print("Four groups based on web, catalog, and store purchases, days since "
          "the last purchase, and wine spend. Response rates describe past campaigns.")
    groups = [group for group in segments(table) if group]
    profiles = [ezr.clone(table, [table.rows[i] for i in group]) for group in groups]
    # These names describe this file's groups in ascending purchase-count order.
    ordered = sorted(zip(groups, profiles), key=lambda pair: pair[1].cols[0].mu)
    for (group, profile), (name, plan) in zip(ordered, SEGMENT_PLANS):
        count = len(group)
        print(f"\n  {name} | {count:,} customers ({count / len(table.rows):.0%})")
        print(f"  Average purchases: {average(profile, 0, '.1f')} total "
              f"({average(profile, 4, '.1f')} web, {average(profile, 5, '.1f')} catalog, "
              f"{average(profile, 6, '.1f')} store)")
        print(f"  Average days since last purchase: {average(profile, 7, '.0f')} | "
              f"Average spend: {average(profile, 9, ',.0f')} total, "
              f"{average(profile, 8, ',.0f')} on wine | "
              f"Past response rate: {average(profile, 2, '.0%')}")
        print(f"  {plan}")


if __name__ == "__main__":
    main()
