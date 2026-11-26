"""Compare customer groups in the retailer's marketing data."""

import csv
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CAMPAIGNS = tuple(f"ACCEPTEDCMP{i}" for i in range(1, 6))
VISITS = "NUMWEBVISITSMONTH"
WEB = "NUMWEBPURCHASES"
OTHER_CHANNELS = ("NUMSTOREPURCHASES", "NUMCATALOGPURCHASES")
FREQUENT_VISITS = 7
FEW_WEB_PURCHASES = 2


def read_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        columns = [
            (index, name.rstrip("+-"), name[0].isupper())
            for index, name in enumerate(next(reader))
            if not name.endswith("X")
        ]
        return [
            {
                name: None if row[index] == "?" else
                float(row[index]) if numeric else row[index]
                for index, name, numeric in columns
            }
            for row in reader
            if row
        ]


def typical(customers, column):
    values = [row[column] for row in customers if row[column] is not None]
    return f"{median(values):,.1f}".removesuffix(".0") if values else "unavailable"


def no_prior_acceptance(customers):
    histories = [[row[column] for column in CAMPAIGNS] for row in customers]
    known = [history for history in histories if 1 in history or None not in history]
    return f"{sum(1 not in history for history in known) / len(known):.0%}" if known else "unavailable"


def compare(first, second, measures):
    for label, column in measures:
        print(f"  {label} — {typical(first, column)} vs {typical(second, column)}")


def main():
    customers = read_customers()
    ignored = [row for row in customers if row["RESPONSE"] == 0]
    responded = [row for row in customers if row["RESPONSE"] == 1]

    print("What do customers who ignored the last campaign have in common?")
    print(f"  {len(ignored):,} did not respond and {len(responded):,} responded.")
    print("  Nonresponders vs responders")
    print(f"  Accepted none of the five earlier campaigns — "
          f"{no_prior_acceptance(ignored)} vs {no_prior_acceptance(responded)}")
    compare(ignored, responded, [
        ("Typical days since last purchase", "RECENCY"),
        ("Typical recorded total spend", "MNTTOTAL"),
        ("Typical recorded wine spend", "MNTWINES"),
    ])
    print("  For a limited mail and phone budget, test whether prior offer acceptance")
    print("  and recent purchases help you reach more responders per contact.")

    frequent = [
        row for row in customers
        if row[VISITS] is not None and row[VISITS] >= FREQUENT_VISITS
        and row[WEB] is not None
    ]
    few = [row for row in frequent if row[WEB] <= FEW_WEB_PURCHASES]
    more = [row for row in frequent if row[WEB] > FEW_WEB_PURCHASES]

    print("\nWhy do some frequent website visitors hardly ever buy?")
    print(f"  Among {len(frequent):,} customers with at least {FREQUENT_VISITS} visits")
    print(f"  in a month and known web purchase counts, {len(few):,} recorded")
    print(f"  {FEW_WEB_PURCHASES} or fewer web purchases.")
    print("  Frequent visitors with few web purchases vs other frequent visitors")
    compare(few, more, [
        ("Typical monthly web visits", VISITS),
        ("Typical recorded web purchases", WEB),
        ("Typical recorded store purchases", OTHER_CHANNELS[0]),
        ("Typical recorded catalog purchases", OTHER_CHANNELS[1]),
        ("Typical recorded total spend", "MNTTOTAL"),
    ])
    print("  These visitors also tend to buy less in stores and through the catalog,")
    print("  although some still shop offline. Frequent visits alone are a weak")
    print("  signal for picking shoppers to contact.")
    print("  The data has no visit-level activity or matched visit and purchase dates,")
    print("  so it cannot tell us why people browse or give a visit-to-purchase rate.")


if __name__ == "__main__":
    main()
