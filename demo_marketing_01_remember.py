"""Rank customers and describe four shopping groups using the marketing CSV."""

import csv
import random
from pathlib import Path
from statistics import mean, median, pstdev


CHANNELS = ("NUMWEBPURCHASES", "NUMCATALOGPURCHASES", "NUMSTOREPURCHASES")
CHANNEL_NAMES = ("online", "catalog", "in-store")
DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        header = next(reader)
        for record, row in enumerate(reader, start=1):
            fields = {
                name.rstrip("+-"): (
                    None if value == "?" else float(value) if name[0].isupper() else value
                )
                for name, value in zip(header, row)
                if not name.endswith("X")
            }
            purchases = tuple(fields[name] for name in CHANNELS)
            yield {
                "record": record,
                "purchases": purchases,
                "orders": None if None in purchases else sum(purchases),
                "tenure": fields["CUSTOMER_DAYS"],
                "complaint": fields["COMPLAIN"],
                "recency": fields["RECENCY"],
                "response": fields["RESPONSE"],
            }


def show_best(customers):
    eligible = [
        c for c in customers
        if c["complaint"] == 0 and c["orders"] is not None
        and c["orders"] > 0 and c["tenure"] is not None
    ]
    print("\nWho are our best customers?")
    print("Start with frequent buyers who have been customers longest and have no recorded complaint.")
    print("Tenure and purchase count get equal weight after scaling each to its observed range.")
    print("Purchase count adds web, catalog, and store orders. Deal purchases may overlap.")
    if not eligible:
        print("No customers have the complete qualifying history.")
        return

    ranges = {
        key: (min(c[key] for c in eligible), max(c[key] for c in eligible))
        for key in ("orders", "tenure")
    }

    def priority(customer):
        score = sum(
            (customer[key] - low) / (high - low)
            for key, (low, high) in ranges.items() if high > low
        )
        recency = customer["recency"]
        return -score, recency if recency is not None else float("inf"), customer["record"]

    print(f"Showing up to 10 of {len(eligible):,} qualifying customers. Ties favor more recent purchases.")
    print("Record 1 is the first data row. Use these record numbers to find the matching source rows.")
    print(f"{'Record':>6}  {'Orders':>6}  {'Days as customer':>16}  {'Days since purchase':>19}  Last offer response")
    for c in sorted(eligible, key=priority)[:10]:
        recency = "Unknown" if c["recency"] is None else f"{c['recency']:.0f}"
        response = {0: "No", 1: "Yes"}.get(c["response"], "Unknown")
        print(f"{c['record']:6}  {c['orders']:6.0f}  {c['tenure']:16.0f}  {recency:>19}  {response}")


def distance_squared(first, second):
    return sum((a - b) ** 2 for a, b in zip(first, second))


def cluster(points, count):
    rng = random.Random(42)
    best_error = float("inf")
    best_labels = []
    unique_points = list(dict.fromkeys(points))
    count = min(count, len(unique_points))
    for _ in range(12):
        centers = rng.sample(unique_points, count)
        previous = []
        for _ in range(100):
            labels = [
                min(range(count), key=lambda i: distance_squared(point, centers[i]))
                for point in points
            ]
            if labels == previous:
                break
            groups = [[] for _ in centers]
            for point, label in zip(points, labels):
                groups[label].append(point)
            centers = [
                tuple(map(mean, zip(*group))) if group else center
                for group, center in zip(groups, centers)
            ]
            previous = labels
        error = sum(distance_squared(p, centers[label]) for p, label in zip(points, labels))
        if error < best_error:
            best_error, best_labels = error, labels
    return best_labels


def show_groups(customers):
    print("\nWhat types of customers do we have?")
    print("Groups are based on purchase frequency and the mix of web, catalog, and store orders.")
    print("Past offer response is shown separately to help compare groups before a mail or phone test.")
    complete = [c for c in customers if c["orders"] is not None]
    if not complete:
        print("No customers have complete purchase counts.")
        return
    features = [
        (c["orders"], *(n / (c["orders"] or 1) for n in c["purchases"]))
        for c in complete
    ]
    scales = [(mean(column), pstdev(column) or 1) for column in zip(*features)]
    points = [
        tuple((value - average) / spread for value, (average, spread) in zip(row, scales))
        for row in features
    ]
    groups = {}
    for customer, label in zip(complete, cluster(points, 4)):
        groups.setdefault(label, []).append(customer)
    overall_orders = median(c["orders"] for c in complete)
    used_names = set()
    for group in sorted(groups.values(), key=lambda g: -mean(c["orders"] for c in g)):
        orders = mean(c["orders"] for c in group)
        channel_totals = [sum(column) for column in zip(*(c["purchases"] for c in group))]
        total_orders = sum(channel_totals)
        largest, second, *_ = sorted(channel_totals, reverse=True)
        channel = CHANNEL_NAMES[channel_totals.index(largest)]
        if largest - second < 0.10 * total_orders:
            channel = "multi-channel"
        frequency = "Frequent" if orders >= overall_orders else "Occasional"
        name = f"{frequency} {channel} shoppers" if total_orders else "No recorded purchases"
        if name in used_names:
            name += f" (about {orders:.0f} orders)"
        used_names.add(name)
        responses = [c["response"] for c in group if c["response"] is not None]
        response = f"{mean(responses):.0%} of {len(responses):,} known" if responses else "unknown"
        print(f"\n{name} — {len(group):,} customers ({len(group) / len(complete):.0%} of grouped customers)")
        print(f"  Average orders per customer {orders:.1f}. Past offer response {response}.")
        if total_orders:
            mix = ", ".join(
                f"{total / total_orders:.0%} {channel_name}"
                for channel_name, total in zip(CHANNEL_NAMES, channel_totals)
            )
            print(f"  Share of orders by channel — {mix}.")
    excluded = len(customers) - len(complete)
    if excluded:
        print(f"\n{excluded:,} customers had missing purchase counts and were left ungrouped.")
    print("\nFor the first outreach test, start with a small batch from the group with")
    print("the strongest past offer response. Keep a similar group uncontacted to measure lift.")
    print("Shopping channels describe purchases. The data gives no response rates by contact method.")


def main():
    customers = list(load_customers())
    print(f"Customer outreach review — {len(customers):,} customer records")
    show_best(customers)
    show_groups(customers)


if __name__ == "__main__":
    main()
