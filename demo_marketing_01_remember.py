"""Print a customer shortlist and shopping segments for Sam's campaign."""

import csv
import math
import random
import statistics
from collections import Counter
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
TENURE = "CUSTOMER_DAYS+"
COMPLAINT = "COMPLAIN-"
RESPONSE = "RESPONSE+"


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = [name for name in reader.fieldnames if not name.endswith("X")]
        return [
            (line, {
                name: None if row[name].strip() in {"?", ""}
                else float(row[name]) if name[0].isupper() else row[name].strip()
                for name in columns
            })
            for line, row in enumerate(reader, start=2)
        ]


def purchases(row):
    counts = [row[channel] for channel in CHANNELS]
    if any(count is None for count in counts):
        return None
    return sum(counts)


def percentiles(values):
    counts = Counter(values)
    ranks = {}
    below = 0
    for value, count in sorted(counts.items()):
        ranks[value] = (below + count / 2) / len(values)
        below += count
    return ranks


def print_shortlist(customers):
    eligible = [
        (line, row, purchases(row))
        for line, row in customers
        if row[COMPLAINT] == 0 and row[TENURE] is not None
        and purchases(row) is not None
    ]
    print("1. Who are our best customers?")
    print("Start with the customers below for a small outreach test.")
    print("Everyone on the list has zero recorded complaints. We give equal weight")
    print("to how long they've been customers and how many purchases they made")
    print("across web, catalog and stores.")
    if not eligible:
        print("No customers have the required data and zero recorded complaints.")
        return

    tenure_rank = percentiles([row[TENURE] for _, row, _ in eligible])
    purchase_rank = percentiles([count for _, _, count in eligible])

    def priority(customer):
        line, row, count = customer
        return (-(tenure_rank[row[TENURE]] + purchase_rank[count]), -count, line)

    print(f"Showing up to 10 of {len(eligible):,} eligible customers.")
    print("CSV line is the lookup reference because the file has no customer ID.")
    print(f"{'CSV line':>8}  {'Customer days':>13}  {'Purchases':>9}  {'Last offer response'}")
    for line, row, count in sorted(eligible, key=priority)[:10]:
        response = {0: "No", 1: "Yes"}.get(row[RESPONSE], "Unknown")
        print(f"{line:8d}  {row[TENURE]:13.0f}  {count:9.0f}  {response}")
    print("Offer response is historical. Customer tenure describes the past,")
    print("and this file does not show who stayed after a campaign.")


def cluster(points, count):
    """Try several seeded k-means starts and keep the tightest grouping."""
    rng = random.Random(42)
    best_error = math.inf
    for _ in range(8):
        centers = rng.sample(points, count)
        previous = None
        for _ in range(60):
            groups = [[] for _ in centers]
            for index, point in enumerate(points):
                nearest = min(range(count), key=lambda i: math.dist(point, centers[i]))
                groups[nearest].append(index)
            if groups == previous:
                break
            previous = groups
            centers = [
                tuple(map(statistics.mean, zip(*(points[i] for i in group))))
                if group else rng.choice(points)
                for group in groups
            ]
        error = sum(
            math.dist(points[index], center) ** 2
            for group, center in zip(groups, centers) for index in group
        )
        if error < best_error:
            best_error, best_groups = error, groups
    return [group for group in best_groups if group]


def print_segments(customers):
    print("\n2. What types of customers do we have?")
    profiles = []
    for _, row in customers:
        count = purchases(row)
        spend = row["MNTTOTAL"]
        if count is None or spend is None:
            continue
        shares = [row[channel] / count if count else 0 for channel in CHANNELS]
        profiles.append((row, count, spend, shares))

    if not profiles:
        print("No customers have spending and purchase-channel data.")
        return
    # Log spend to reduce skew, then standardize so each input has comparable scale.
    inputs = [
        (count, math.log1p(spend), *shares)
        for _, count, spend, shares in profiles
    ]
    columns = list(zip(*inputs))
    means = [statistics.mean(column) for column in columns]
    scales = [statistics.pstdev(column) or 1 for column in columns]
    points = [
        tuple((value - mean) / scale for value, mean, scale in zip(point, means, scales))
        for point in inputs
    ]
    groups = cluster(points, min(5, len(set(points))))
    print("Groups reflect purchase count, total spend and mix of shopping channels.")
    print(f"Grouped {len(profiles):,} customers. {len(customers) - len(profiles):,} "
          "had missing shopping data.")
    print("Spend is in the source's units. Response rates use known last-offer outcomes.")

    median_count = statistics.median(profile[1] for profile in profiles)
    channel_names = ("Web", "Catalog", "Store")
    plans = (
        "Test a mail offer customers can redeem online.",
        "Test a small catalog mailing featuring products they can reorder.",
        "Test a mailed offer redeemable in-store.",
    )
    for number, group in enumerate(
        sorted(groups, key=lambda g: statistics.mean(profiles[i][2] for i in g),
               reverse=True), start=1
    ):
        members = [profiles[i] for i in group]
        avg_count = statistics.mean(member[1] for member in members)
        avg_spend = statistics.mean(member[2] for member in members)
        mix = [statistics.mean(member[3][i] for member in members) for i in range(3)]
        main_channel = max(range(3), key=mix.__getitem__)
        frequency = "Frequent" if avg_count >= median_count else "Occasional"
        outcomes = [row[RESPONSE] for row, *_ in members if row[RESPONSE] in (0, 1)]
        response = f"{statistics.mean(outcomes):.0%} of {len(outcomes):,}" if outcomes else "unknown"
        name = f"{frequency} shoppers, {channel_names[main_channel].lower()}-leaning"
        if frequency == "Occasional" and mix[2] >= 0.65:
            name = "Light shoppers who buy mostly in-store"
        print(f"\n{number}. {name} ({len(group):,} customers)")
        print(f"   Average purchases {avg_count:.1f}  |  Average spend {avg_spend:,.0f}")
        print("   Average share of purchases  " + "  |  ".join(
            f"{name} {share:.0%}" for name, share in zip(channel_names, mix)
        ))
        print(f"   Last offer response  {response}")
        plan = plans[main_channel] if avg_count >= median_count else (
            "Use a small win-back mailing before spending on phone outreach."
        )
        if frequency == "Occasional" and mix[2] >= 0.65:
            plan = "Hold off on paid outreach and test an offer at checkout."
        print(f"   {plan}")
    print("\nFor phone outreach, start with a small test on the shortlist and compare")
    print("purchases against a similar group you leave uncontacted.")


if __name__ == "__main__":
    customers = read_customers()
    print_shortlist(customers)
    print_segments(customers)
