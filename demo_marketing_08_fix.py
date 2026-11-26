"""Find the closest observed customer profiles for two marketing questions."""

import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PROFILE = (
    ("INCOME", "income"),
    ("AGE", "age"),
    ("KIDHOME", "children at home"),
    ("TEENHOME", "teens at home"),
    ("CUSTOMER_DAYS+", "days as a customer"),
)
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
INACTIVE_DAYS = 60


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        return [
            {
                name: None if value in ("?", "") else float(value)
                if name[0].isupper() else value
                for name, value in row.items()
                if not name.endswith("X")
            }
            for row in csv.DictReader(source)
        ]


def discount_share(customer):
    counts = [customer[name] for name in ("NUMDEALSPURCHASES+", *CHANNELS)]
    if any(count is None or count < 0 for count in counts):
        return None
    deals, *channels = counts
    total = sum(channels)
    if total > 0 and deals <= total:
        return deals / total
    return None


@dataclass
class Match:
    distance: float
    customer: dict
    peer: dict


def profile_columns(customers):
    columns = []
    for name, label in PROFILE:
        values = [row[name] for row in customers if row[name] is not None]
        if values and max(values) > min(values):
            columns.append((name, label, max(values) - min(values)))
    return columns


def profile_distance(customer, peer, columns):
    # A missing value contributes no evidence that two profiles are similar.
    gaps = [
        abs(customer[name] - peer[name]) / span
        if customer[name] is not None and peer[name] is not None else 1.0
        for name, _, span in columns
    ]
    return sum(gaps) / len(gaps)


def closest_matches(customers, peers, columns):
    if not peers or not columns:
        return []
    matches = []
    for customer in customers:
        matches.append(
            min(
                (Match(profile_distance(customer, peer, columns), customer, peer)
                 for peer in peers),
                key=lambda match: match.distance,
            )
        )
    return matches


def describe_matches(customers, peers, columns, measure, render, gap_unit):
    matches = closest_matches(customers, peers, columns)
    print(f"Compared {len(customers):,} customers with {len(peers):,} possible peers.")
    if not matches:
        print("There are too few usable profiles for a comparison.")
        return

    closest = min(matches, key=lambda match: match.distance)
    customer_value = measure(closest.customer)
    peer_value = measure(closest.peer)
    profile_gaps = []
    for name, label, _ in columns:
        before, after = closest.customer[name], closest.peer[name]
        if before is None or after is None:
            profile_gaps.append(f"{label} unavailable")
        elif before != after:
            profile_gaps.append(f"{label} differs by {abs(before - after):,g}")
    detail = ", ".join(profile_gaps) if profile_gaps else "all matching traits agree"
    typical_gap = median(
        measure(match.customer) - measure(match.peer) for match in matches
    )
    print(f"Closest profiles ({detail}): {render(customer_value)} versus "
          f"{render(peer_value)} for the peer.")
    print(f"Across all nearest-peer comparisons, the median gap was "
          f"{typical_gap:.1f} {gap_unit}.")


def main():
    customers = load_customers()
    columns = profile_columns(customers)
    print("Each customer is paired with the closest eligible peer by income, age, "
          "children and teens at home, and time as a customer. "
          "Each trait is weighted equally after scaling to its observed range. "
          "A peer can be used more than once.")

    print("\n1. Customers who last bought more than 60 days ago")
    known_recency = [row for row in customers if row["RECENCY"] is not None]
    inactive = [row for row in known_recency if row["RECENCY"] > INACTIVE_DAYS]
    responding = [
        row for row in known_recency
        if row["RECENCY"] <= INACTIVE_DAYS and row["RESPONSE+"] == 1
    ]
    print("Peers bought within the last 60 days and accepted the latest campaign.")
    describe_matches(
        inactive, responding, columns, lambda row: row["RECENCY"],
        lambda value: f"{value:g} days since the last purchase", "days",
    )

    print("\n2. Customers who make most purchases on discount")
    discount_customers, full_price_customers = [], []
    excluded = 0
    for row in customers:
        share = discount_share(row)
        if share is None:
            excluded += 1
        elif share > 0.5:
            discount_customers.append(row)
        elif share < 0.5:
            full_price_customers.append(row)

    print("Discount share is deal purchases divided by total web, catalog, and "
          "store purchases. Each group made more than half of its purchases at "
          "its respective price type.")
    print(f"Even splits and {excluded:,} records without a usable purchase share "
          "were left out.")
    describe_matches(
        discount_customers, full_price_customers, columns,
        lambda row: 100 * discount_share(row),
        lambda value: f"{value:.1f}% of purchases on discount", "percentage points",
    )

    print("\nThese are observed differences between similar customers. "
          "They do not establish what would change a customer's behavior.")


if __name__ == "__main__":
    main()
