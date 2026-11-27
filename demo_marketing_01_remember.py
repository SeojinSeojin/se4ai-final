"""Identify priority customers and group them by shopping behavior."""

import csv
from pathlib import Path
from statistics import mean, median


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")


def load_customers(path=DATA):
    with path.open(newline="", encoding="utf-8-sig") as source:
        for line, row in enumerate(csv.DictReader(source), start=2):
            yield line, {
                name: None if value in ("?", "") else
                float(value) if name[0].isupper() else value
                for name, value in row.items() if not name.endswith("X")
            }


def purchases(row):
    counts = [row[name] for name in CHANNELS]
    return None if None in counts else sum(counts)


def print_shortlist(customers):
    eligible = [
        (line, count, row["CUSTOMER_DAYS+"], row["RESPONSE+"])
        for line, row in customers
        if row["COMPLAIN-"] == 0
        and (count := purchases(row)) is not None
        and row["CUSTOMER_DAYS+"] is not None
    ]
    print("Who are our best customers?")
    print("Start with the customers below for a small outreach pilot.")
    print("We require zero recorded complaints and give equal weight to purchase")
    print("count and customer tenure, scaled to the ranges among eligible customers.")
    print("A recorded campaign response breaks ties. File line numbers include the header.")
    if not eligible:
        print("No customers have the records needed for this shortlist.")
        return

    limits = [(min(values), max(values)) for values in zip(*(r[1:3] for r in eligible))]

    def priority(record):
        line, count, days, response = record
        score = sum(
            (value - low) / (high - low) if high > low else 0
            for value, (low, high) in zip((count, days), limits)
        )
        return score, response if response is not None else -1, -line

    print(f"{len(eligible):,} of {len(customers):,} customers qualify. Top candidates:")
    print(f"{'CSV line':>8} {'Purchases':>10} {'Tenure (days)':>14} {'Campaign response':>18}")
    response_labels = {1: "Yes", 0: "No", None: "Unknown"}
    for line, count, days, response in sorted(eligible, key=priority, reverse=True)[:10]:
        print(f"{line:8d} {count:10.0f} {days:14.0f} {response_labels[response]:>18}")
    print("Purchases combine store, online and catalog orders. Tenure and past")
    print("response describe customer history. This list is a starting point for a pilot.")


def shopping_profile(row):
    count = purchases(row)
    wine, total = row["MNTWINES"], row["MNTTOTAL"]
    if None in (count, wine, total):
        return None
    web, catalog, _ = (row[name] for name in CHANNELS)
    return count, web / count if count else 0, catalog / count if count else 0, wine / total if total else 0


def group_profiles(profiles, groups=4):
    """Cluster profiles with min-max scaling and deterministic k-means."""
    limits = [(min(values), max(values)) for values in zip(*profiles)]
    points = [
        tuple((x - low) / (high - low) if high > low else 0
              for x, (low, high) in zip(profile, limits))
        for profile in profiles
    ]
    seeds = sorted(set(points))
    groups = min(groups, len(seeds))
    centers = [seeds[(2 * i + 1) * len(seeds) // (2 * groups)] for i in range(groups)]
    for _ in range(100):
        buckets = [[] for _ in centers]
        for index, point in enumerate(points):
            nearest = min(
                range(groups),
                key=lambda i: sum((x - y) ** 2 for x, y in zip(point, centers[i])),
            )
            buckets[nearest].append(index)
        updated = [
            tuple(map(mean, zip(*(points[i] for i in bucket)))) if bucket else center
            for bucket, center in zip(buckets, centers)
        ]
        if updated == centers:
            break
        centers = updated
    return [bucket for bucket in buckets if bucket]


def print_segments(customers):
    print("\nWhat types of customers do we have?")
    records = [
        (profile, row["RESPONSE+"]) for _, row in customers
        if (profile := shopping_profile(row)) is not None
    ]
    if not records:
        print("No customers have enough shopping data to group.")
        return
    profiles, responses = zip(*records)
    buckets = group_profiles(profiles)
    print(f"{len(records):,} of {len(customers):,} customers grouped by "
          "purchase count, online and catalog order shares, and wine spend share.")
    overall_orders = median(profile[0] for profile in profiles)
    for number, bucket in enumerate(sorted(
        buckets, key=lambda group: mean(profiles[i][0] for i in group), reverse=True
    ), start=1):
        orders, web, catalog, wine = map(mean, zip(*(profiles[i] for i in bucket)))
        store = mean(1 - sum(profiles[i][1:3]) if profiles[i][0] else 0 for i in bucket)
        frequent = orders >= overall_orders
        wine_focused = wine >= 0.5
        frequency = "Frequent" if frequent else "Occasional"
        focus = "wine-focused" if wine_focused else "mixed-basket"
        known = [responses[i] for i in bucket if responses[i] is not None]
        response = f"{mean(known):.0%}" if known else "unknown"
        offer = "a wine offer" if wine_focused else "a grocery offer"
        if catalog >= web:
            action = f"Test {offer} in a small catalog mailing."
        elif frequent:
            action = f"Test {offer} online and in store."
        else:
            action = f"Try {offer} in store before spending on mail or phone."
        print(f"{number}. {frequency} {focus} shoppers ({len(bucket):,} customers)")
        print(f"   Average {orders:.1f} purchases | Store {store:.0%}, online {web:.0%}, "
              f"catalog {catalog:.0%} | Wine {wine:.0%} of spend")
        print(f"   Recorded campaign response: {response} (among {len(known):,} known). {action}")


if __name__ == "__main__":
    customers = list(load_customers())
    print_shortlist(customers)
    print_segments(customers)
