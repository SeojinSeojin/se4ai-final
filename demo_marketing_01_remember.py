"""Print a customer shortlist and four shopping profiles for Sam."""

import csv
from pathlib import Path
from statistics import mean, median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
FEATURES = ("RECENCY", *CHANNELS, "MNTTOTAL")


def read_customers(path=None):
    with (DATA if path is None else path).open(newline="", encoding="utf-8-sig") as source:
        for line, row in enumerate(csv.DictReader(source), start=2):
            yield line, {
                name: None if value == "?" else float(value) if name[0].isupper() else value
                for name, value in row.items()
                if not name.endswith("X")
            }


def purchase_count(row):
    return sum(row[channel] for channel in CHANNELS)


def print_shortlist(customers):
    required = (*CHANNELS, "CUSTOMER_DAYS+", "RECENCY")
    eligible = [
        (line, row) for line, row in customers
        if row["COMPLAIN-"] == 0 and all(row[name] is not None for name in required)
    ]
    print("1. Who are our best customers?")
    if not eligible:
        print("No customers have zero recorded complaints and complete purchase and tenure data.")
        return

    def tenure(customer):
        return customer[1]["CUSTOMER_DAYS+"]

    def purchases(customer):
        return purchase_count(customer[1])

    def scale(metric):
        values = [metric(customer) for customer in eligible]
        low, high = min(values), max(values)
        return low, high - low or 1

    tenure_min, tenure_span = scale(tenure)
    purchase_min, purchase_span = scale(purchases)

    def priority(customer):
        score = (
            (tenure(customer) - tenure_min) / tenure_span
            + (purchases(customer) - purchase_min) / purchase_span
        )
        return -score, customer[1]["RECENCY"], customer[0]

    print("Start with these customers. All have zero recorded complaints.")
    print("Tenure and purchase count get equal weight after scaling.")
    print("Recent purchases break ties. Line numbers locate records in the source CSV.")
    for line, row in sorted(eligible, key=priority)[:10]:
        response = {0: "no", 1: "yes"}.get(row["RESPONSE+"], "unknown")
        print(f"  Line {line:>4} | {row['CUSTOMER_DAYS+']:,.0f} days as a customer"
              f" | {purchase_count(row):.0f} purchases | last purchase {row['RECENCY']:.0f}"
              f" days ago | recorded campaign response {response}")


def shopping_groups(customers):
    columns = [[row[name] for _, row in customers if row[name] is not None]
               for name in FEATURES]
    medians = [median(column) if column else 0 for column in columns]
    spans = [(max(column) - min(column) or 1) if column else 1 for column in columns]
    points = [
        tuple((row[name] if row[name] is not None else middle) / span
              for name, middle, span in zip(FEATURES, medians, spans))
        for _, row in customers
    ]

    def distance(a, b):
        return sum((x - y) ** 2 for x, y in zip(a, b))

    centers = [min(points)]
    while len(centers) < 4:
        next_center = max(points, key=lambda p: min(distance(p, c) for c in centers))
        if next_center in centers:
            break
        centers.append(next_center)

    for _ in range(100):
        groups = [[] for center in centers]
        for index, point in enumerate(points):
            nearest = min(range(len(centers)), key=lambda i: distance(point, centers[i]))
            groups[nearest].append(index)
        updated = [tuple(mean(axis) for axis in zip(*(points[i] for i in group)))
                   if group else center for group, center in zip(groups, centers)]
        if updated == centers:
            break
        centers = updated
    return [[customers[i] for i in group] for group in groups if group]


def print_groups(customers):
    print("\n2. What types of customers do we have?")
    print("Groups use days since last purchase, purchases by channel, and total spending.")
    print("Missing shopping values use the column median for grouping.")

    def average(group, name):
        values = [row[name] for _, row in group if row[name] is not None]
        return mean(values) if values else 0

    groups = sorted(shopping_groups(customers), key=lambda g: average(g, "MNTTOTAL"))
    spend_split = median(average(group, "MNTTOTAL") for group in groups)
    recency_split = median(average(group, "RECENCY") for group in groups)
    profiles = {
        (False, True): ("Recent light shoppers", "Try a low-cost offer to encourage a second trip."),
        (False, False): ("Lapsed light shoppers", "Give this group the lowest mail and phone priority."),
        (True, True): ("Active big spenders", "Start here for a targeted mail offer."),
        (True, False): ("Lapsed big spenders", "Test a win-back offer with a small batch."),
    }
    for group in groups:
        web, catalog, store = (average(group, channel) for channel in CHANNELS)
        spend = average(group, "MNTTOTAL")
        recency = average(group, "RECENCY")
        responses = [row["RESPONSE+"] for _, row in group if row["RESPONSE+"] in (0, 1)]
        rate = f"{mean(responses):.0%}" if responses else "unknown"
        name, action = profiles[spend > spend_split, recency <= recency_split]
        print(f"  {name} | {len(group):,} customers ({len(group) / len(customers):.0%})"
              f" | average spend {spend:,.0f} | last purchase {recency:.0f} days ago")
        print(f"    Average purchases by channel: web {web:.1f}, catalog {catalog:.1f},"
              f" store {store:.1f}. Recorded campaign response: {rate}.")
        print(f"    {action}")


def main():
    customers = list(read_customers())
    print(f"Customer outreach priorities | {len(customers):,} customer records\n")
    print_shortlist(customers)
    if customers:
        print_groups(customers)


if __name__ == "__main__":
    main()
