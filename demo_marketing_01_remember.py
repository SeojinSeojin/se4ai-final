"""Print a customer shortlist and segments from the retailer's MOOT CSV."""

import csv
from pathlib import Path
from random import Random
from statistics import mean, median, pstdev


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
TENURE = "CUSTOMER_DAYS+"
COMPLAINT = "COMPLAIN-"
RESPONSE = "RESPONSE+"
FEATURES = (*CHANNELS, "RECENCY", "MNTTOTAL", TENURE)


def load_customers(path=None):
    with (DATA if path is None else path).open(newline="", encoding="utf-8-sig") as source:
        return [
            {
                name: None if value == "?" else float(value)
                if name[0].isupper() else value
                for name, value in record.items()
                if not name.endswith("X")
            }
            for record in csv.DictReader(source)
        ]


def purchases(customer):
    counts = [customer[channel] for channel in CHANNELS]
    return None if None in counts else sum(counts)


def show_shortlist(customers):
    eligible = [
        (row, customer[TENURE], purchases(customer), customer[RESPONSE])
        for row, customer in enumerate(customers, 1)
        if customer[COMPLAINT] == 0 and customer[TENURE] is not None
        and purchases(customer) is not None
    ]
    longest = max(tenure for _, tenure, _, _ in eligible) or 1
    most_purchases = max(count for _, _, count, _ in eligible) or 1
    ranked = sorted(
        eligible,
        key=lambda entry: (
            entry[1] / longest + entry[2] / most_purchases,
            entry[3] == 1,
        ),
        reverse=True,
    )
    print("1. Who are our best customers?")
    print("Start with these 10 customers. Each has zero recorded complaints.")
    print("Purchase counts combine web, catalog, and store orders.")
    print("Tenure and purchase count have equal weight after scaling to their")
    print("observed maxima. A recorded campaign response breaks score ties.")
    print("Data row   Days as customer   Purchases   Campaign response")
    for row, tenure, count, response in ranked[:10]:
        reply = {0: "No", 1: "Yes", None: "Unknown"}[response]
        print(f"{row:>8}   {tenure:>16,.0f}   {count:>9,.0f}   {reply}")
    print("Data rows start at 1 immediately below the CSV header.")


def cluster(customers, count=4):
    columns = []
    for feature in FEATURES:
        observed = [customer[feature] for customer in customers if customer[feature] is not None]
        center, scale = mean(observed), pstdev(observed) or 1
        fill = median(observed)
        columns.append([
            ((fill if customer[feature] is None else customer[feature]) - center) / scale
            for customer in customers
        ])
    points = list(zip(*columns))
    centers = Random(42).sample(points, count)
    previous = None
    for _ in range(100):
        assignments = [
            min(range(count), key=lambda i: sum(
                (value - target) ** 2 for value, target in zip(point, centers[i])
            ))
            for point in points
        ]
        if assignments == previous:
            break
        previous = assignments
        groups = [[] for _ in centers]
        for point, index in zip(points, assignments):
            groups[index].append(point)
        centers = [
            tuple(map(mean, zip(*group))) if group else center
            for group, center in zip(groups, centers)
        ]
    members = [[] for _ in centers]
    for customer, index in zip(customers, assignments):
        members[index].append(customer)
    return [group for group in members if group]


def average(group, field):
    return mean(customer[field] for customer in group if customer[field] is not None)


def show_segments(customers):
    groups = sorted(cluster(customers), key=lambda group: average(group, "MNTTOTAL"))
    print("\n2. What customer types can we plan for?")
    print("Groups are based on spending, purchases by channel, time since the")
    print("last purchase, and tenure. Campaign response is reported separately.")
    profiles = (
        ("Inactive low spenders", "Try a low-cost win-back offer before spending on calls."),
        ("Recent low-spend shoppers", "Try an offer that brings them back for their next shop."),
        ("Longtime regulars", "Try a loyalty offer featuring familiar products."),
        ("High-spending multichannel shoppers", "Give this group first priority for a mail or phone test."),
    )
    for group, (name, plan) in zip(groups, profiles):
        print(f"\n{name} ({len(group):,} customers)")
        print(
            f"Average recorded spend {average(group, 'MNTTOTAL'):,.0f}"
            f" | last purchase {average(group, 'RECENCY'):.0f} days ago"
            f" | tenure {average(group, TENURE):,.0f} days"
            f" | web/catalog/store purchases "
            f"{'/'.join(f'{average(group, field):.1f}' for field in CHANNELS)}"
            f" | campaign response {average(group, RESPONSE):.0%}"
        )
        print(plan)


if __name__ == "__main__":
    customers = load_customers()
    show_shortlist(customers)
    show_segments(customers)
