"""Find the closest observed customers on opposite sides of two marketing questions."""

import csv
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ("NUMWEBPURCHASES", "NUMCATALOGPURCHASES", "NUMSTOREPURCHASES")
PROFILE = {
    "AGE": "Age",
    "INCOME": "Income",
    "KIDHOME": "Children at home",
    "TEENHOME": "Teens at home",
    "CUSTOMER_DAYS": "Days as a customer",
    "RECENCY": "Days since last purchase",
    "MNTTOTAL": "Total recorded spending",
    "NUMWEBPURCHASES": "Online purchases",
    "NUMCATALOGPURCHASES": "Catalog purchases",
    "NUMSTOREPURCHASES": "In-store purchases",
    "NUMWEBVISITSMONTH": "Website visits per month",
}


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = {
            name: name.rstrip("+-") for name in reader.fieldnames
            if not name.endswith("X")
        }
        for row in reader:
            yield reader.line_num, {
                columns[name]: None if value == "?" else
                float(value) if name[0].isupper() else value
                for name, value in row.items() if name in columns
            }


def deal_counts(row):
    deals = row["NUMDEALSPURCHASES"]
    channels = [row[field] for field in CHANNELS]
    if deals is None or None in channels:
        return None
    total = sum(channels)
    if total > 0 and 0 <= deals <= total:
        return deals, total
    return None


def compare(customers, targets, peers, fields):
    profiles = {
        line: tuple(row[field] for field in fields)
        for line, row in customers
        if all(row[field] is not None for field in fields)
    }
    target_lines = [line for line in targets if line in profiles]
    peer_lines = [line for line in peers if line in profiles]
    print(f"Compared {len(target_lines):,} of {len(targets):,} customers with "
          f"{len(peer_lines):,} of {len(peers):,} eligible peers using complete profiles.")
    if not target_lines or not peer_lines:
        print("There are too few complete profiles for a comparison.")
        return None

    scales = [max(values) - min(values) or 1 for values in zip(*profiles.values())]

    def distance(first, second):
        return sum(abs(a - b) / scale for a, b, scale in
                   zip(profiles[first], profiles[second], scales)) / len(fields)

    nearest = [
        min((distance(line, peer), line, peer) for peer in peer_lines)
        for line in target_lines
    ]
    gap, first, second = min(nearest)
    print(f"Closest pair: CSV lines {first:,} and {second:,}.")
    print(f"Their average gap is {gap:.2%} of the observed field ranges. "
          f"The median closest gap across customers is {median(x[0] for x in nearest):.2%}.")
    changes = [(field, a, b) for field, a, b in
               zip(fields, profiles[first], profiles[second]) if a != b]
    if changes:
        print("Where the pair differs, from the customer to the peer:")
        for field, a, b in changes:
            print(f"  {PROFILE.get(field, 'Purchases with a deal')}: {a:,g} to {b:,g}")
    else:
        print("The pair has identical values on the matching fields.")
    return first, second


def main():
    customers = list(read_customers())
    print("1. Customers who last bought more than 60 days ago")
    print("Compared customers who passed on the last campaign with customers "
          "who said yes and also last bought more than 60 days ago.")
    inactive = [(line, row) for line, row in customers
                if row["RECENCY"] is not None and row["RECENCY"] > 60]
    compare(customers,
            [line for line, row in inactive if row["RESPONSE"] == 0],
            [line for line, row in inactive if row["RESPONSE"] == 1],
            (*PROFILE, "NUMDEALSPURCHASES"))

    print("\n2. Customers who mostly buy on discount")
    print("Mostly means more than half of purchases. Full-price purchases are "
          "estimated as online, catalog and in-store purchases minus deal purchases.")
    deals = {}
    for line, row in customers:
        counts = deal_counts(row)
        if counts is not None:
            deals[line] = counts
    ties = sum(2 * count == total for count, total in deals.values())
    print(f"Left out {ties:,} evenly split histories and "
          f"{len(customers) - len(deals):,} histories without usable purchase counts.")
    pair = compare(customers,
                   [line for line, (count, total) in deals.items() if 2 * count > total],
                   [line for line, (count, total) in deals.items() if 2 * count < total],
                   tuple(PROFILE))
    if pair:
        first, second = pair
        a, total_a = deals[first]
        b, total_b = deals[second]
        print(f"Deal purchases go from {a:g} of {total_a:g} ({a / total_a:.0%}) "
              f"to {b:g} of {total_b:g} ({b / total_b:.0%}).")

    print("\nEach match gives equal weight to the listed profile factors after scaling "
          "by their observed ranges. Matching uses age, income, household, tenure, "
          "recency, spend, channel purchases and web visits. The first comparison "
          "also matches on deal purchases.")
    print("These are observed differences in past customer records. A close match "
          "can help identify customers to test with an offer.")


if __name__ == "__main__":
    main()
