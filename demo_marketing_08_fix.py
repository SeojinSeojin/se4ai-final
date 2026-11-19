"""Compare marketing customer groups with their nearest observed counterparts."""

import csv
from pathlib import Path
from statistics import median


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
MATCH_FIELDS = ("INCOME", "AGE", "KIDHOME", "TEENHOME", "CUSTOMER_DAYS+",
                "RECENCY", "purchases")


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for record in csv.DictReader(source):
            customer = {
                name: None if value == "?" else float(value) if name[0].isupper() else value
                for name, value in record.items()
                if not name.endswith("X")
            }
            counts = [customer[name] for name in CHANNELS]
            purchases = sum(counts) if None not in counts else None
            deals = customer["NUMDEALSPURCHASES+"]
            customer["purchases"] = purchases
            customer["deal share"] = (
                deals / purchases
                if purchases and deals is not None and 0 <= deals <= purchases
                else None
            )
            yield customer


def nearest_pairs(customers, group, comparison):
    # Use one range per matching field across the dataset. Keep the group
    # outcomes (campaign response and deal share) out of the distance.
    profiles = [[] for _ in customers]
    for field in MATCH_FIELDS:
        observed = [row[field] for row in customers if row[field] is not None]
        if not observed or min(observed) == max(observed):
            continue
        low, high = min(observed), max(observed)
        for row, profile in zip(customers, profiles):
            value = row[field]
            profile.append(None if value is None else (value - low) / (high - low))

    def distance(left, right):
        return sum(
            1 if a is None or b is None else abs(a - b)
            for a, b in zip(profiles[left], profiles[right])
        )

    pairs = []
    for left in group:
        score, right = min((distance(left, right), right) for right in comparison)
        pairs.append((score, left, right))
    return pairs


def describe(customers, group, comparison, measures):
    print(f"Compared {len(group)} customers with {len(comparison)} possible matches.")
    if not group or not comparison:
        print("There are too few eligible customers for this comparison.")
        return

    pairs = nearest_pairs(customers, group, comparison)
    _, left, right = min(pairs)
    print("Closest observed pair (customer in question → comparison customer)")
    for field, label, factor, unit in measures:
        first, second = customers[left][field], customers[right][field]
        value_unit = "%" if field == "deal share" else unit
        if first is not None and second is not None:
            print(f"  {label}  {first * factor:,.1f}{value_unit} → {second * factor:,.1f}{value_unit}")

    print("Typical change across nearest matches (median of the paired differences)")
    for field, label, factor, unit in measures:
        differences = [
            (customers[right][field] - customers[left][field]) * factor
            for _, left, right in pairs
            if customers[left][field] is not None and customers[right][field] is not None
        ]
        if differences:
            change = median(differences)
            print(f"  {label}  {change:+,.1f}{unit}")


def main():
    customers = list(read_customers())
    dormant = [i for i, row in enumerate(customers)
               if row["RECENCY"] is not None and row["RECENCY"] > 60]
    print("1. Who still responds after more than 60 days without a purchase?")
    print("Both groups had gone more than 60 days without buying. The comparison")
    print("customers accepted the latest campaign, and the first group did not.")
    describe(
        customers,
        [i for i in dormant if customers[i]["RESPONSE+"] == 0],
        [i for i in dormant if customers[i]["RESPONSE+"] == 1],
        [
            ("RECENCY", "Days since last purchase", 1, " days"),
            ("ACCEPTEDCMPOVERALL", "Earlier campaigns accepted", 1, ""),
            ("MNTTOTAL", "Recorded spending", 1, ""),
        ],
    )

    shares = [(i, row["deal share"]) for i, row in enumerate(customers)
              if row["deal share"] is not None]
    print("\n2. How do mostly-discount shoppers differ from mostly-full-price shoppers?")
    print("Discount share is deal purchases divided by web, catalog and store purchases.")
    print("The comparison uses strict majorities and leaves out unusable purchase counts.")
    describe(
        customers,
        [i for i, share in shares if share > 0.5],
        [i for i, share in shares if share < 0.5],
        [
            ("deal share", "Purchases on a deal", 100, " percentage points"),
            ("MNTTOTAL", "Recorded spending", 1, ""),
            ("RESPONSE+", "Latest campaign response (1 = yes)", 1, ""),
        ],
    )
    print("\nMatches use income, age, children and teens at home, customer tenure,")
    print("days since last purchase and purchase count. A comparison customer can")
    print("match more than once. These are observed differences from past campaigns.")


if __name__ == "__main__":
    main()
