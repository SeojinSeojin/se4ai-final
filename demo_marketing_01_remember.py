"""Rank customers and group them by observed shopping behavior."""

from collections import defaultdict
from itertools import chain
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ("NUMWEBPURCHASES", "NUMCATALOGPURCHASES", "NUMSTOREPURCHASES")
PROFILE = ("Purchases+", "Spend", "Recency", "Tenure+", "WineShare", "StoreShare")
TYPE_LABELS = (
    ("Occasional shoppers", "Frequent shoppers"),
    ("Low spenders", "High spenders"),
    ("Recent shoppers", "Shoppers due for a win-back"),
    ("Newer customers", "Long-time customers"),
    ("Mixed-basket shoppers", "Wine-focused shoppers"),
    ("Web and catalog shoppers", "Store-first shoppers"),
)
ACTIONS = (
    ("Try one low-cost offer to encourage a repeat purchase.",
     "Use replenishment offers for products they buy repeatedly."),
    ("Lead with a small, easy-to-redeem offer.",
     "Reserve premium offers for customers with a history of responding."),
    ("Follow up with an offer that complements their last purchase.",
     "Test a single win-back offer before committing more budget."),
    ("Send a welcome offer that encourages a second purchase.",
     "Recognize their tenure with a loyalty offer."),
    ("Promote a grocery bundle across categories.",
     "Feature a wine offer with a food pairing."),
    ("Make the offer easy to redeem online or by catalog.",
     "Mail a coupon redeemable in store."),
)


def sum_known(values):
    return "?" if "?" in values else sum(values)


def share(part, total):
    return "?" if "?" in (part, total) or total == 0 else part / total


def customer_data():
    source = ezr.csv(str(DATA))
    header = next(source)
    columns = {
        name.rstrip("+-"): index
        for index, name in enumerate(header)
        if not name.endswith("X")
    }

    for record, row in enumerate(source, start=1):
        def value(name):
            return row[columns[name]]

        purchases = sum_known([value(channel) for channel in CHANNELS])
        spend, tenure = value("MNTTOTAL"), value("CUSTOMER_DAYS")
        profile = [
            purchases, spend, value("RECENCY"), tenure,
            share(value("MNTWINES"), spend),
            share(value("NUMSTOREPURCHASES"), purchases),
        ]
        yield record, profile, value("COMPLAIN"), value("RESPONSE")


def show_best(customers):
    goals = ezr.Tbl(chain(
        [["Purchases+", "Tenure+"]],
        ([profile[0], profile[3]] for _, profile, _, _ in customers),
    ))
    eligible = [
        (ezr.ydist(goals, [profile[0], profile[3]]), response != 1,
         record, profile, response)
        for record, profile, complaints, response in customers
        if complaints == 0 and "?" not in (profile[0], profile[3])
    ]
    print("WHO ARE OUR BEST CUSTOMERS?")
    print("Start with customers who have no complaint on record.")
    print("Rank them by purchase count and time as a customer, equally weighted.")
    print("Use an observed campaign response to break ties.")
    print("Record numbers count data rows from 1. The file has no customer IDs.")
    print()
    print(f"{'Record':>8} {'Purchases':>10} {'Tenure (days)':>15} {'Campaign response':>19}")
    ranked = sorted(eligible)
    for _, _, record, profile, response in ranked[:10]:
        response_label = {1: "Yes", 0: "No"}.get(response, "Unknown")
        print(f"{record:>8} {profile[0]:>10} {profile[3]:>15} {response_label:>19}")

    responders = [str(record) for _, _, record, _, response in ranked if response == 1]
    if responders:
        print("\nFor a limited contact budget, start with the highest-ranked customers")
        print("who also responded to the recorded campaign.")
        print("Their record numbers are " + ", ".join(responders[:5]) + ".")


def cluster(points, count):
    """Fit deterministic k-means to the scaled shopping profiles."""
    def distance(point, center):
        return sum((a - b) ** 2 for a, b in zip(point, center))

    centers = [min(points, key=lambda point: distance(point, [0.5] * len(PROFILE)))]
    while len(centers) < count:
        centers.append(max(points, key=lambda point: min(
            distance(point, center) for center in centers
        )))

    previous = None
    for _ in range(100):
        assignments = [
            min(range(count), key=lambda index: distance(point, centers[index]))
            for point in points
        ]
        groups = defaultdict(list)
        for index, group in enumerate(assignments):
            groups[group].append(index)
        if assignments == previous:
            break
        previous = assignments
        for group, members in groups.items():
            centers[group] = [
                sum(values) / len(members)
                for values in zip(*(points[index] for index in members))
            ]
    return groups


def show_types(customers):
    baseline = ezr.Tbl(chain([list(PROFILE)], (row[1] for row in customers)))
    points = [
        [ezr.norm(col, value) if value != "?" else 0.5
         for col, value in zip(baseline.cols.values(), profile)]
        for _, profile, _, _ in customers
    ]
    groups = cluster(points, count=4)
    overall = [sum(values) / len(points) for values in zip(*points)]
    used_labels = set()

    print("\nCUSTOMER TYPES")
    print("Groups reflect shopping behavior. The response rates describe past results.")
    for members in sorted(groups.values(), key=len, reverse=True):
        rows = [customers[index] for index in members]
        center = [sum(values) / len(members)
                  for values in zip(*(points[index] for index in members))]
        differences = [value - average for value, average in zip(center, overall)]
        for feature in sorted(range(len(PROFILE)), key=lambda i: -abs(differences[i])):
            direction = int(differences[feature] > 0)
            label = TYPE_LABELS[feature][direction]
            if label not in used_labels:
                used_labels.add(label)
                break

        summary = ezr.clone(baseline, [row[1] for row in rows])
        orders, spend, recency, tenure, wine, store = (
            f"{ezr.mid(col):{style}}" if col.n else "unknown"
            for col, style in zip(summary.cols.values(),
                                  (".1f", ",.0f", ".0f", ",.0f", ".0%", ".0%"))
        )
        responses = [response for _, _, _, response in rows if response != "?"]
        rate = f"{sum(responses) / len(responses):.1%}" if responses else "unknown"
        print(f"\n{label} ({len(rows):,} customers, {len(rows) / len(customers):.0%})")
        print(f"  On average, {orders} purchases, {spend} spent in recorded units, "
              f"and {recency} days since last purchase.")
        print(f"  Average tenure {tenure} days, wine share of spend {wine}, "
              f"and store share of purchases {store}. Campaign response {rate}.")
        print(f"  {ACTIONS[feature][direction]}")


def main():
    customers = list(customer_data())
    show_best(customers)
    show_types(customers)


if __name__ == "__main__":
    main()
