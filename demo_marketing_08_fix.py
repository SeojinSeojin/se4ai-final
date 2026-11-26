"""Compare each customer with the closest observed customer in the other group."""

import csv
from pathlib import Path
from statistics import median, quantiles

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
PROFILE = ("INCOME", "KIDHOME", "TEENHOME", "AGE", "CUSTOMER_DAYS+", "MNTTOTAL")


def read_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        for line, raw in enumerate(csv.DictReader(source), start=2):
            row = {
                name: None if value == "?" else float(value) if name[0].isupper() else value
                for name, value in raw.items()
                if not name.endswith("X")
            }
            counts = [row[name] for name in CHANNELS]
            total = sum(counts) if None not in counts else None
            deals = row["NUMDEALSPURCHASES+"]
            row["deal_share"] = (
                deals / total if total and deals is not None and 0 <= deals <= total else None
            )
            row["purchases"] = total
            row["line"] = line
            yield row


def profiles(customers, fields):
    # Central ranges keep extreme values from dominating the scale of a field.
    scaled = [[] for _ in customers]
    for field in fields:
        observed = [row[field] for row in customers if row[field] is not None]
        if len(set(observed)) < 2:
            continue
        cuts = quantiles(observed, n=20, method="inclusive")
        spread = cuts[-1] - cuts[0] or max(observed) - min(observed)
        for row, profile in zip(customers, scaled):
            value = row[field]
            profile.append(None if value is None else (value - cuts[0]) / spread)
    return scaled


def distance(left, right):
    # Missing fields provide no evidence of similarity.
    gaps = [min(abs(a - b), 1.0) if a is not None and b is not None else 1.0
            for a, b in zip(left, right)]
    return sum(gaps) / len(gaps) if gaps else 1.0


def compare(customers, left_group, right_group, fields, metric, unit, gap_unit, multiplier=1):
    scaled = profiles(customers, fields)
    peers = [(row, profile) for row, profile in zip(customers, scaled) if right_group(row)]
    pairs = []
    for row, profile in zip(customers, scaled):
        if not left_group(row) or not peers:
            continue
        gap, _, peer = min(
            (distance(profile, other_profile), other["line"], other)
            for other, other_profile in peers
        )
        pairs.append((gap, row["line"], row, peer))

    if not pairs:
        print("  The data does not contain both groups needed for this comparison.")
        return

    gap, _, row, peer = min(pairs)
    value = row[metric] * multiplier
    peer_value = peer[metric] * multiplier
    gaps = [abs(a[metric] - b[metric]) * multiplier for _, _, a, b in pairs]
    print(f"  Closest pair (CSV lines {row['line']} and {peer['line']})")
    print(f"  The two customers had {value:.1f} and {peer_value:.1f} {unit}, "
          f"a gap of {abs(value - peer_value):.1f} {gap_unit}.")
    print(f"  Across {len(pairs):,} customers matched to their nearest peer, "
          f"the smallest gap was {min(gaps):.1f} {gap_unit} "
          f"and the median gap was {median(gaps):.1f} {gap_unit}.")
    print(f"  The closest pair's average scaled profile difference was {gap:.1%}.")


def main():
    customers = list(read_customers())
    print("Each customer is matched to the closest eligible peer. Peers can be reused.")
    print("Matching gives equal weight to income, children, teens, age, customer tenure,")
    print("total spending, and purchase count, with each measure put on a common scale.")

    print("\n1. Customers who last bought more than 60 days ago")
    print("  Peers bought within 60 days and accepted the latest campaign.")
    print("  This comparison also matches on the share of purchases made on a deal.")
    compare(
        customers,
        lambda row: row["RECENCY"] is not None and row["RECENCY"] > 60,
        lambda row: row["RECENCY"] is not None and row["RECENCY"] <= 60
        and row["RESPONSE+"] == 1,
        PROFILE + ("purchases", "deal_share"),
        "RECENCY", "days since their last purchase", "days",
    )
    overdue_responders = sum(row["RECENCY"] is not None and row["RECENCY"] > 60
                            and row["RESPONSE+"] == 1 for row in customers)
    print(f"  {overdue_responders} customers past 60 days also accepted the latest campaign.")

    print("\n2. Customers who mostly buy on discount")
    print("  Peers made fewer than half their purchases on a deal. Deal share uses")
    print("  all recorded web, catalog, and store purchases. Exactly half is excluded.")
    print("  This comparison also matches on days since the last purchase.")
    compare(
        customers,
        lambda row: row["deal_share"] is not None and row["deal_share"] > 0.5,
        lambda row: row["deal_share"] is not None and row["deal_share"] < 0.5,
        PROFILE + ("purchases", "RECENCY"),
        "deal_share", "percent of purchases on a deal", "percentage points", multiplier=100,
    )
    print("\nThese are observed differences between customers. "
          "The data alone cannot tell us what would change their behavior.")


if __name__ == "__main__":
    main()
