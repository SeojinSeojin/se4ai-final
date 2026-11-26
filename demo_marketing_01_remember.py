"""Rank customers and find practical marketing segments in the MOOT CSV."""

import csv
import math
import random
from collections import Counter
from pathlib import Path
from statistics import mean, median, pstdev


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
TENURE = "CUSTOMER_DAYS+"
COMPLAINT = "COMPLAIN-"
RESPONSE = "RESPONSE+"


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = [name for name in reader.fieldnames if not name.endswith("X")]
        return [
            (reader.line_num, {
                name: None if row[name] == "?" else
                float(row[name]) if name[0].isupper() else row[name]
                for name in columns
            })
            for row in reader
        ]


def order_count(row):
    counts = [row[name] for name in CHANNELS]
    if None not in counts:
        return sum(counts)
    return None


def percentile_ranks(values):
    """Give tied values the midpoint of their shared rank interval."""
    counts = Counter(values)
    below = 0
    ranks = {}
    for value, count in sorted(counts.items()):
        ranks[value] = (below + count / 2) / len(values)
        below += count
    return ranks


def print_priority_list(customers):
    eligible = []
    for line, row in customers:
        orders = order_count(row)
        if row[COMPLAINT] == 0 and row[TENURE] is not None and orders:
            eligible.append((line, row[TENURE], orders, row))

    print("1. Who should get the first calls or mailings?")
    print("Start with customers who have purchased, have no recorded complaint,")
    print("and rank highly on both time as a customer and number of purchases.")
    print("Tenure and purchase count carry equal weight. CSV line numbers")
    print("identify the records because this export has no customer ID.")
    if not eligible:
        print("No customers meet those criteria with the available data.")
        return

    tenure_ranks = percentile_ranks([days for _, days, _, _ in eligible])
    order_ranks = percentile_ranks([orders for _, _, orders, _ in eligible])
    ranked = sorted(
        eligible,
        key=lambda item: (
            -(tenure_ranks[item[1]] + order_ranks[item[2]]), item[0]
        ),
    )
    print(f"Showing the first {min(10, len(ranked))} of {len(ranked):,} eligible customers.")
    print(f"{'CSV line':>8}  {'Tenure (days)':>13}  {'Purchases':>9}  {'Last offer response'}")
    for line, days, orders, row in ranked[:10]:
        response = {0: "No", 1: "Yes", None: "Unknown"}[row[RESPONSE]]
        print(f"{line:8}  {days:13.0f}  {orders:9.0f}  {response}")
    print("The last offer response is historical. Use these ranks as a starting")
    print("point for outreach, then measure purchases and responses from the campaign.")


def customer_features(row):
    orders = order_count(row)
    remote_share = (
        (row[CHANNELS[0]] + row[CHANNELS[1]]) / orders if orders else None
    )
    return orders, row["MNTTOTAL"], row["RECENCY"], remote_share


def standardized(features):
    columns = []
    for values in zip(*features):
        known = [value for value in values if value is not None]
        fill = median(known) if known else 0
        filled = [fill if value is None else value for value in values]
        center = mean(filled)
        scale = pstdev(filled) or 1
        columns.append([(value - center) / scale for value in filled])
    return list(zip(*columns))


def cluster(points, count=4):
    """Fit k-means from several reproducible starts and keep the best fit."""
    rng = random.Random(42)
    best_error = math.inf
    best_groups = None
    unique_points = list(dict.fromkeys(points))

    def assign(centers):
        groups = [[] for _ in centers]
        for index, point in enumerate(points):
            nearest = min(range(count), key=lambda group: math.dist(point, centers[group]))
            groups[nearest].append(index)
        return groups

    for _ in range(12):
        centers = rng.sample(unique_points, count)
        for _ in range(100):
            groups = assign(centers)
            updated = [
                tuple(mean(values) for values in zip(*(points[i] for i in group)))
                if group else rng.choice(points)
                for group in groups
            ]
            if centers == updated:
                break
            centers = updated
        groups = assign(centers)
        if any(not group for group in groups):
            continue
        error = sum(
            math.dist(points[i], center) ** 2
            for group, center in zip(groups, centers)
            for i in group
        )
        if error < best_error:
            best_error, best_groups = error, groups
    return best_groups


def average_label(values, format_spec):
    known = [value for value in values if value is not None]
    return format(mean(known), format_spec) if known else "unknown"


def print_segments(customers):
    features = [customer_features(row) for _, row in customers]
    groups = cluster(standardized(features))
    groups.sort(key=lambda group: mean(
        features[i][1] for i in group if features[i][1] is not None
    ), reverse=True)
    # Within each spending tier, show the more recent group first.
    for start in (0, 2):
        groups[start:start + 2] = sorted(groups[start:start + 2], key=lambda group: mean(
            features[i][2] for i in group if features[i][2] is not None
        ))
    plans = [
        ("Regular shoppers", "Try a replenishment offer for everyday favorites."),
        ("Less recent high spenders", "Test a premium wine or grocery win-back offer by mail."),
        ("Recent light shoppers", "Test a low-cost offer to encourage another visit."),
        ("Lapsed light shoppers", "Try a small win-back mailing before committing phone time."),
    ]

    print("\n2. What types of customers do we have?")
    print("Four groups based on purchase count, spending, days since last purchase,")
    print("and the share of purchases through the web or catalog. Each measure")
    print("was put on a comparable scale. Missing values use the typical value")
    print("for grouping. The figures below average the recorded values.")
    for (name, plan), group in zip(plans, groups):
        orders, spend, recency, remote = zip(*(features[i] for i in group))
        response = [customers[i][1][RESPONSE] for i in group]
        print(f"\n{name} ({len(group):,} customers, {len(group) / len(customers):.0%})")
        print(f"  {average_label(orders, '.1f')} purchases on average, "
              f"{average_label(spend, ',.0f')} in average recorded spend, "
              f"{average_label(recency, '.0f')} days since last purchase on average.")
        print(f"  {average_label(remote, '.0%')} average web/catalog purchase share. "
              f"{average_label(response, '.0%')} responded to the last offer.")
        print(f"  {plan}")


def main():
    customers = load_customers()
    print(f"Marketing priorities for Sam | {len(customers):,} customer records\n")
    print_priority_list(customers)
    print_segments(customers)


if __name__ == "__main__":
    main()
