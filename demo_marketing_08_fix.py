"""Compare each marketing cohort with its nearest observed customer peers."""

from itertools import chain
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
CHANNELS = ("NUMWEBPURCHASES", "NUMCATALOGPURCHASES", "NUMSTOREPURCHASES")
PROFILE = ("AGE", "INCOME", "KIDHOME", "TEENHOME", "CUSTOMER_DAYS")


def compare(names, rows, group, peers, profile, measures):
    """Match each customer to the peer with the smallest ezr profile distance."""
    if not group or not peers:
        print("There are too few records to make this comparison.")
        return

    # Project onto the chosen match fields. Tenure is a match field here,
    # even though the original CSV marks it as a goal to maximize.
    table = ezr.Tbl(chain([list(profile)], (
        [row[names[key]] for key in profile] for row in rows
    )))
    projected = {id(row): values for row, values in zip(rows, table.rows)}
    peer_profiles = [(row, projected[id(row)]) for row in peers]
    matches = []
    for customer in group:
        values = projected[id(customer)]
        distance, _, peer = min(
            (ezr.xdist(table, values, candidate), index, row)
            for index, (row, candidate) in enumerate(peer_profiles)
        )
        matches.append((distance, customer, peer))

    print(f"Matched {len(matches):,} customers against {len(peers):,} eligible peers.")
    distance, customer, peer = min(matches, key=lambda match: match[0])
    print(f"Closest observed pair (profile distance {distance:.3f} on a 0–1 scale).")
    labels = {
        "AGE": "age", "INCOME": "income", "KIDHOME": "children at home",
        "TEENHOME": "teens at home", "CUSTOMER_DAYS": "days as a customer",
        "RECENCY": "days since last purchase",
    }
    print("  Profile values, customer → peer")
    print("  " + ", ".join(
        f"{labels[key]} {customer[names[key]]} → {peer[names[key]]}"
        for key in profile
    ))
    print("  Shopping history, customer → peer")
    for label, value, unit in measures:
        print(f"    {label} {display(value(customer), unit)} → {display(value(peer), unit)}")

    print("  Typical difference across matched pairs (median peer minus customer)")
    for label, value, unit in measures:
        differences = []
        for _, customer, peer in matches:
            left, right = value(customer), value(peer)
            if left != "?" and right != "?":
                differences.append(right - left)
        if differences:
            change = median(differences)
            suffix = " percentage points" if unit == "%" else ""
            print(f"    {label} {change:+,.2f}{suffix}")


def display(value, unit):
    return "unknown" if value == "?" else f"{value:,.2f}%" if unit == "%" else f"{value:,g}"


def main():
    source = ezr.Tbl(ezr.csv(str(DATA)))
    names = {name.rstrip("+-"): index for index, name in enumerate(source.names)
             if not name.endswith("X")}
    rows = source.rows

    def value(key):
        return lambda row: row[names[key]]

    recency = value("RECENCY")
    response = value("RESPONSE")
    deals = value("NUMDEALSPURCHASES")

    def discount_percent(row):
        counts = [row[names[key]] for key in CHANNELS]
        count = deals(row)
        if "?" in counts or count == "?":
            return "?"
        total = sum(counts)
        return 100 * count / total if total > 0 and 0 <= count <= total else "?"

    print("Customers who went more than 60 days without buying")
    lapsed = [row for row in rows if recency(row) != "?" and recency(row) > 60]
    print(f"{sum(response(row) == 1 for row in lapsed):,} of {len(lapsed):,} "
          "already accepted the latest campaign. The comparison focuses on "
          "lapsed customers who did not record an acceptance.")
    print("Peers accepted the latest campaign and may also be lapsed. "
          "Matches use age, income, children and teens at home, and customer tenure.")
    compare(names, rows, [row for row in lapsed if response(row) == 0],
            [row for row in rows if response(row) == 1], PROFILE, [
                ("Days since last purchase", recency, ""),
                ("Web purchases", value("NUMWEBPURCHASES"), ""),
                ("Catalog purchases", value("NUMCATALOGPURCHASES"), ""),
                ("Store purchases", value("NUMSTOREPURCHASES"), ""),
                ("Recorded acceptance of latest campaign (1 = yes)", response, ""),
            ])

    print("\nCustomers who mostly buy on discount")
    print("Discount share is deal purchases divided by web, catalog and store "
          "purchases combined. Over 50% counts as mostly discount and under "
          "50% as mostly full price. Ties and unusable counts are skipped.")
    print("Matches also use days since last purchase.")
    known = [(row, discount_percent(row)) for row in rows]
    compare(names, rows,
            [row for row, share in known if share != "?" and share > 50],
            [row for row, share in known if share != "?" and share < 50],
            (*PROFILE, "RECENCY"), [
                ("Discount share", discount_percent, "%"),
                ("Deal purchases", deals, ""),
                ("Web purchases", value("NUMWEBPURCHASES"), ""),
                ("Catalog purchases", value("NUMCATALOGPURCHASES"), ""),
                ("Store purchases", value("NUMSTOREPURCHASES"), ""),
            ])
    print("\nThese comparisons describe past behavior. The records do not "
          "show whether a mail or phone contact would change it.")


if __name__ == "__main__":
    main()
