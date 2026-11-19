"""Compare lapsed and discount-shopping customers with similar customers."""

import csv
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PROFILE = {
    "AGE": "age",
    "INCOME": "income",
    "KIDHOME": "children at home",
    "TEENHOME": "teens at home",
    "CUSTOMER_DAYS+": "days as a customer",
}
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
LAPSED_DAYS = 60


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        return [
            {
                name: None if value == "?" else float(value) if name[0].isupper() else value
                for name, value in row.items()
                if not name.endswith("X")
            }
            for row in csv.DictReader(source)
        ]


def has_values(customer, columns):
    return all(customer[column] is not None for column in columns)


def discount_share(customer):
    columns = (*CHANNELS, "NUMDEALSPURCHASES+")
    if not has_values(customer, columns):
        return None
    total = sum(customer[column] for column in CHANNELS)
    deals = customer["NUMDEALSPURCHASES+"]
    if total > 0 and 0 <= deals <= total:
        return deals / total
    return None


def nearest_pairs(targets, comparisons):
    """Find one comparison for each target, allowing comparisons to be reused."""
    pool = targets + comparisons
    ranges = {
        column: max(row[column] for row in pool) - min(row[column] for row in pool)
        for column in PROFILE
    }
    active = [column for column, span in ranges.items() if span > 0]

    def distance(left, right):
        if not active:
            return 0
        return sum(abs(left[c] - right[c]) / ranges[c] for c in active) / len(active)

    pairs = []
    for target in targets:
        comparison = min(comparisons, key=lambda row: distance(target, row))
        pairs.append((distance(target, comparison), target, comparison))
    return pairs


def closest_pair(targets, comparisons):
    if not targets or not comparisons:
        print("There are too few usable customer records for this comparison.")
        return None
    pairs = nearest_pairs(targets, comparisons)
    _, target, comparison = min(pairs, key=lambda pair: pair[0])
    differences = [
        f"{label} ({target[column]:,.0f} vs. {comparison[column]:,.0f})"
        for column, label in PROFILE.items()
        if target[column] != comparison[column]
    ]
    if differences:
        print("In the closest pair, the profile differences are " + ", ".join(differences) + ".")
    else:
        print("The closest pair matches on every profile detail we used.")
    return target, comparison, pairs


def compare_lapsed(customers):
    print("\n1. Customers who last bought more than 60 days ago")
    observed = [row for row in customers if has_values(row, ("RECENCY", "RESPONSE+"))]
    lapsed = [row for row in observed if row["RECENCY"] > LAPSED_DAYS]
    recent_responders = [
        row for row in observed if row["RECENCY"] <= LAPSED_DAYS and row["RESPONSE+"] == 1
    ]
    print(f"We compared {len(lapsed):,} lapsed customers with {len(recent_responders):,} "
          "customers who bought within 60 days and responded to the recorded campaign.")
    if lapsed:
        responded = sum(row["RESPONSE+"] == 1 for row in lapsed)
        print(f"{responded:,} lapsed customers ({responded / len(lapsed):.1%}) also responded.")
    result = closest_pair(lapsed, recent_responders)
    if result:
        target, comparison, pairs = result
        response = "responded" if target["RESPONSE+"] == 1 else "did not respond"
        typical_gap = median(a["RECENCY"] - b["RECENCY"] for _, a, b in pairs)
        print(f"The lapsed customer last bought {target['RECENCY']:.0f} days ago and {response}. "
              f"The recent customer last bought {comparison['RECENCY']:.0f} days ago and responded.")
        print(f"Across the nearest matches, the lapsed customer typically last bought "
              f"{typical_gap:g} days earlier (median gap).")


def compare_discount(customers):
    print("\n2. Customers who make most purchases on discount")
    shares = [(row, discount_share(row)) for row in customers]
    discount = [row for row, share in shares if share is not None and share > 0.5]
    full_price = [row for row, share in shares if share is not None and share < 0.5]
    unusable = sum(share is None for _, share in shares)
    tied = sum(share == 0.5 for _, share in shares)
    print("We treat discounted purchases as part of the web, catalog and store purchase total, "
          "and count the remaining purchases as full price.")
    print(f"We compared {len(discount):,} mostly-discount shoppers with {len(full_price):,} "
          f"mostly-full-price shoppers, leaving out {tied:,} even splits and "
          f"{unusable:,} records without a usable purchase total or discount count.")
    result = closest_pair(discount, full_price)
    if result:
        target, comparison, pairs = result
        typical_gap = median(discount_share(a) - discount_share(b) for _, a, b in pairs)
        print(f"In that pair, the two customers made {discount_share(target):.1%} and "
              f"{discount_share(comparison):.1%} of their purchases on discount, respectively.")
        print(f"Across the nearest matches, the mostly-discount shoppers typically made "
              f"{typical_gap * 100:.1f} percentage points more of their purchases on discount "
              "(median gap).")


def main():
    customers = load_customers()
    profiles = [row for row in customers if has_values(row, PROFILE)]
    print("Customer comparisons for Sam")
    print("Closest means most alike in age, income, children and teens at home, and "
          "time as a customer. Each detail gets equal weight after adjusting for its range.")
    if len(profiles) < len(customers):
        print(f"We left out {len(customers) - len(profiles):,} records with missing profile details.")
    compare_lapsed(profiles)
    compare_discount(profiles)
    print("\nThese comparisons describe past behavior. The data gives no direct measure "
          "of future purchases or whether customers will stay.")


if __name__ == "__main__":
    main()
