"""Compare shoppers with similar profiles using the marketing CSV."""

import csv
from math import isclose
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
NUMERIC_PROFILE = {
    "AGE": "age",
    "INCOME": "annual household income",
    "KIDHOME": "children at home",
    "TEENHOME": "teens at home",
    "CUSTOMER_DAYS+": "days as a customer",
}
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
DETAILS = {
    "RECENCY": ("days since last purchase", ""),
    "ACCEPTEDCMPOVERALL": ("earlier offers accepted", ""),
    "total_orders": ("recorded purchases", ""),
    "MNTWINES": ("wine spending in dataset units", ""),
    "deal_share": ("estimated share of purchases on a deal", "%"),
}


def parse_value(name, raw):
    value = raw.strip()
    if value in ("?", ""):
        return None
    return float(value) if name[0].isupper() else value


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        customers = []
        for record in reader:
            row = {
                name: parse_value(name, raw)
                for name, raw in record.items()
                if not name.endswith("X")
            }
            row["csv_line"] = reader.line_num
            counts = [row[name] for name in CHANNELS]
            total = sum(counts) if None not in counts else None
            deals = row["NUMDEALSPURCHASES+"]
            row["total_orders"] = total
            row["deal_share"] = (
                100 * deals / total
                if total is not None and total > 0 and deals is not None
                and 0 <= deals <= total else None
            )
            for prefix in ("MARITAL_", "EDUCATION_"):
                active = [name[len(prefix):] for name, value in row.items()
                          if name.startswith(prefix) and value == 1]
                row[prefix] = active[0] if len(active) == 1 else None
            customers.append(row)
    return customers


def profiles(customers):
    ranges = {}
    for name in NUMERIC_PROFILE:
        values = sorted(row[name] for row in customers if row[name] is not None)
        if values and values[-1] > values[0]:
            last = len(values) - 1
            low, high = values[round(last * .05)], values[round(last * .95)]
            ranges[name] = high - low or values[-1] - values[0]

    def profile(row):
        numeric = tuple(None if row[name] is None else row[name] / scale
                        for name, scale in ranges.items())
        return numeric, (row["MARITAL_"], row["EDUCATION_"])

    return {row["csv_line"]: profile(row) for row in customers}


def distance(left, right):
    numeric = [min(1, abs(a - b)) for a, b in zip(left[0], right[0])
               if a is not None and b is not None]
    categories = [float(a != b) for a, b in zip(left[1], right[1])
                  if a is not None and b is not None]
    count = len(numeric) + len(categories)
    return sum(numeric + categories) / count if count else float("inf")


def number(value):
    return f"{value:,.1f}".rstrip("0").rstrip(".")


def compare(targets, peers, profile_by_line, details):
    print(f"Compared {len(targets):,} shoppers with {len(peers):,} possible matches.")
    matches = []
    for target in targets:
        profile = profile_by_line[target["csv_line"]]
        if not peers:
            break
        gap, _, peer = min(
            (distance(profile, profile_by_line[row["csv_line"]]), row["csv_line"], row)
            for row in peers
        )
        if gap < float("inf"):
            matches.append((gap, target, peer))
    if not matches:
        print("There were no pairs with comparable profile information.")
        return

    gap, target, peer = min(matches, key=lambda match: match[0])
    print(f"Closest pair: CSV lines {target['csv_line']} and {peer['csv_line']} "
          "(in that order below).")
    differences = []
    for name, label in NUMERIC_PROFILE.items():
        a, b = target[name], peer[name]
        if a is not None and b is not None and not isclose(a, b):
            differences.append(f"{label} {number(a)} vs {number(b)}")
    for name, label in (("MARITAL_", "marital status"), ("EDUCATION_", "education")):
        a, b = target[name], peer[name]
        if a is not None and b is not None and a != b:
            differences.append(f"{label} {a.lower()} vs {b.lower()}")
    print("  Profile differences: " + (", ".join(differences) or
          "none on the profile details available for both shoppers") + ".")

    print("  Purchase and campaign history for that pair:")
    for name in details:
        label, suffix = DETAILS[name]
        a, b = target[name], peer[name]
        if a is not None and b is not None:
            print(f"    {label}: {number(a)}{suffix} vs {number(b)}{suffix}")

    print(f"  Typical differences across {len(matches):,} nearest matches "
          "(first shopper minus their match):")
    for name in details:
        label, suffix = DETAILS[name]
        gaps = [a[name] - b[name] for _, a, b in matches
                if a[name] is not None and b[name] is not None]
        if gaps:
            typical = median(gaps)
            unit = " percentage points" if suffix else ""
            sign = "+" if typical > 0 else ""
            print(f"    {label}: {sign}{number(typical)}{unit}")


def main():
    customers = read_customers()
    profile_by_line = profiles(customers)
    print("Each shopper is matched to the closest profile by age, income, "
          "children and teens at home, time as a customer, marital status and education.")
    print("A match can be used more than once. Typical differences are medians "
          "of the individual pair differences.")

    print("\n1. Shoppers who last bought more than 60 days ago")
    lapsed = [row for row in customers
              if row["RECENCY"] is not None and row["RECENCY"] > 60]
    print("Each shopper who passed on the latest offer is compared with a shopper "
          "who accepted it. Both last bought more than 60 days ago.")
    compare([row for row in lapsed if row["RESPONSE+"] == 0],
            [row for row in lapsed if row["RESPONSE+"] == 1],
            profile_by_line, ("RECENCY", "ACCEPTEDCMPOVERALL", "total_orders"))

    print("\n2. Shoppers who mostly buy on deals vs shoppers who mostly pay full price")
    print("Deal share is deal purchases divided by recorded web, catalog and store "
          "purchases combined. Purchases without a recorded deal count toward full "
          "price. Even splits and unusable counts are left out.")
    with_share = [row for row in customers if row["deal_share"] is not None]
    compare([row for row in with_share if row["deal_share"] > 50],
            [row for row in with_share if row["deal_share"] < 50],
            profile_by_line, ("deal_share", "total_orders", "MNTWINES"))

    print("\nThese comparisons describe past behavior. They cannot tell us whether "
          "a mailing or phone call will change what someone does next.")


if __name__ == "__main__":
    main()
