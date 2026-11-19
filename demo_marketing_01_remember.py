"""Print a contact shortlist and customer segments for the marketing team."""

from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean

import ezr


CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
PROFILE_FIELDS = (*CHANNELS, "NUMDEALSPURCHASES+", "MNTTOTAL", "RECENCY")
PROFILE_LABELS = ("Online orders", "Catalog orders", "Store orders",
                  "Deal purchases", "Spending", "Days since purchase")
RESPONSE = "RESPONSE+"
TENURE = "CUSTOMER_DAYS+"
COMPLAINT = "COMPLAIN-"


def load_customers():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    rows = ezr.csv(str(path))
    headers = next(rows)
    active = [(i, name) for i, name in enumerate(headers) if not name.endswith("X")]
    return [(line, {name: row[i] for i, name in active})
            for line, row in enumerate(rows, start=2)]


def print_shortlist(customers):
    eligible = []
    for line, customer in customers:
        tenure = customer[TENURE]
        counts = [customer[channel] for channel in CHANNELS]
        if customer[COMPLAINT] == 0 and tenure != "?" and "?" not in counts:
            eligible.append([line, tenure, sum(counts)])

    print("1. Who are our best customers?")
    print("Start with customers who have no recorded complaint. Rank them on")
    print("length of customer relationship and number of purchases, with equal weight.")
    print("Purchase counts add online, catalog and store orders.")
    print(f"{len(eligible):,} customers qualify. Showing up to 10.")
    print("Use the CSV line to find each record. The file has no customer IDs.")
    if eligible:
        goals = ezr.Tbl([["LineX", "Tenure+", "Purchases+"], *eligible])
        ranked = sorted(goals.rows, key=lambda row: (ezr.ydist(goals, row), row[0]))
        by_line = dict(customers)
        print(f"{'CSV line':>8}  {'Customer days':>13}  {'Purchases':>9}  Past response")
        for line, tenure, purchases in ranked[:10]:
            response = {0: "No", 1: "Yes"}.get(by_line[line][RESPONSE], "Unknown")
            print(f"{line:>8}  {tenure:>13,}  {purchases:>9,}  {response}")


def cluster(points, count):
    """Group customer profiles around nearby averages using seeded k-means."""
    random = Random(17)

    def distance_squared(a, b):
        return sum((x - y) ** 2 for x, y in zip(a, b))

    centers = [random.choice(points)]
    while len(centers) < count:
        weights = [min(distance_squared(point, center) for center in centers)
                   for point in points]
        if not any(weights):
            break
        centers.append(random.choices(points, weights=weights)[0])

    previous = None
    for _ in range(100):
        assignments = [min(range(len(centers)),
                           key=lambda i: distance_squared(point, centers[i]))
                       for point in points]
        groups = defaultdict(list)
        for index, group in enumerate(assignments):
            groups[group].append(index)
        if assignments == previous:
            break
        previous = assignments
        for group, indices in groups.items():
            centers[group] = tuple(map(mean, zip(*(points[i] for i in indices))))
    return groups.values()


def print_segments(customers):
    profiles = ezr.Tbl([
        list(PROFILE_FIELDS),
        *([customer[field] for field in PROFILE_FIELDS] for _, customer in customers),
    ])
    # Put the six measures on a common scale. Use the overall average for
    # missing inputs to clustering, and report averages from observed values.
    points = [
        tuple(ezr.norm(col, ezr.mid(col) if row[i] == "?" else row[i])
              for i, col in profiles.cols.items())
        for row in profiles.rows
    ]
    groups = sorted(cluster(points, 5), key=len, reverse=True)

    print("\n2. What types of customers do we have?")
    print("Groups reflect where people buy, their deal purchases, spending and")
    print("how recently they bought. Past campaign response is shown for planning.")
    print("Use the suggested offers as starting points for small tests.")
    # Name the most deal-oriented group first. The other four groups
    # naturally form a spending-by-recency grid in this dataset.
    profiles_by_group = [
        (indices, tuple(map(mean, zip(*(points[i] for i in indices)))))
        for indices in groups
    ]
    deal_group = max(profiles_by_group, key=lambda group: group[1][3])
    others = sorted((group for group in profiles_by_group if group is not deal_group),
                    key=lambda group: group[1][4])
    light, heavy = others[:2], others[2:]
    labels = (
        ("Recent light shoppers", "Test a small offer on everyday groceries."),
        ("Lapsed light shoppers", "Test a low-cost win-back mailer."),
        ("Recent high spenders", "Test a premium grocery and wine offer."),
        ("Lapsed high spenders", "Test a win-back offer on premium favorites."),
    )
    ordered = sorted(light, key=lambda group: group[1][5])
    ordered += sorted(heavy, key=lambda group: group[1][5])
    segments = [(group[0], *label) for group, label in zip(ordered, labels)]
    segments.append((deal_group[0], "Deal seekers", "Test a time-limited discount."))

    response_rates = []
    for indices, name, plan in sorted(segments, key=lambda segment: -len(segment[0])):
        selected = [customers[j][1] for j in indices]
        responses = [c[RESPONSE] for c in selected if c[RESPONSE] in (0, 1)]
        response = "unknown"
        if responses:
            rate = mean(responses)
            response_rates.append((rate, name))
            response = f"{rate:.1%}"
        print(f"\n{name} | {len(indices):,} customers ({len(indices) / len(customers):.1%})")
        averages = []
        for field, label in zip(PROFILE_FIELDS, PROFILE_LABELS):
            values = [c[field] for c in selected if c[field] != "?"]
            average = f"{mean(values):,.1f}" if values else "unknown"
            averages.append(f"{label} {average}")
        print("  Averages per customer: " + ", ".join(averages))
        print(f"  Past campaign response: {response} ({len(responses):,} known). {plan}")
    if response_rates:
        rate, name = max(response_rates)
        print(f"\nFor a first contact test, start with {name.lower()}.")
        print(f"They had the highest recorded campaign response ({rate:.1%}).")


def main():
    customers = load_customers()
    print(f"Customer marketing review | {len(customers):,} records\n")
    print_shortlist(customers)
    print_segments(customers)


if __name__ == "__main__":
    main()
