"""Describe two customer groups in the retailer's marketing data."""

from pathlib import Path

import ezr


# Each entry gives the source column, a client-facing label, and a display format.
HOUSEHOLD = [
    ("INCOME", "Recorded income (average)", ",.0f"),
    ("KIDHOME", "Children at home (average count)", ".2f"),
    ("TEENHOME", "Teenagers at home (average count)", ".2f"),
    ("CUSTOMER_DAYS", "Days as a customer (average)", ",.0f"),
]


def print_profile(table, columns, group, comparison, measures, limit):
    """Show the largest average gaps relative to each measure's overall spread."""
    left = ezr.clone(table, group)
    right = ezr.clone(table, comparison)
    differences = []
    for name, label, precision in measures:
        at = columns[name]
        spread = ezr.div(table.cols[at])
        if not spread or not left.cols[at].n or not right.cols[at].n:
            continue
        a, b = ezr.mid(left.cols[at]), ezr.mid(right.cols[at])
        differences.append((abs(a - b) / spread, label, a, b, precision))

    for _, label, a, b, precision in sorted(differences, reverse=True)[:limit]:
        print(f"  - {label}: {a:{precision}} vs {b:{precision}}.")


def print_previous_campaigns(columns, ignored, responded):
    at = columns["ACCEPTEDCMPOVERALL"]
    rates = []
    for group in (ignored, responded):
        recorded = [row[at] for row in group if row[at] != "?"]
        rates.append(f"{sum(value > 0 for value in recorded) / len(recorded):.0%}"
                     if recorded else "unavailable")
    print(f"  - Accepted at least one earlier campaign: {rates[0]} vs {rates[1]}.")


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    columns = {col.txt.rstrip("+-"): at for at, col in table.cols.items()}

    response = columns["RESPONSE"]
    ignored = [row for row in table.rows if row[response] == 0]
    responded = [row for row in table.rows if row[response] == 1]
    total = len(ignored) + len(responded)
    print("1. What do customers who ignored the last campaign have in common?")
    print(f"{len(ignored):,} of {total:,} customers with a recorded response "
          f"({len(ignored) / total:.0%}) did not accept the offer.")
    print("Non-responders compared with customers who accepted:")
    print_previous_campaigns(columns, ignored, responded)
    print_profile(table, columns, ignored, responded, HOUSEHOLD + [
        ("RECENCY", "Days since last purchase (average)", ".1f"),
        ("MNTTOTAL", "Recorded spending (average)", ",.0f"),
    ], limit=4)

    visits = columns["NUMWEBVISITSMONTH"]
    purchases = columns["NUMWEBPURCHASES"]
    frequent = [row for row in table.rows
                if row[visits] != "?" and row[visits] >= 7 and row[purchases] != "?"]
    low = [row for row in frequent if row[purchases] <= 2]
    higher = [row for row in frequent if row[purchases] > 2]

    print("\n2. Why do some frequent website visitors hardly ever buy?")
    print(f"Among {len(frequent):,} customers with at least 7 website visits in the "
          f"recorded month and a known web purchase count, {len(low):,} "
          f"({len(low) / len(frequent):.0%}) had 0–2 recorded web purchases.")
    print("Customers with 0–2 web purchases compared with those with 3 or more:")
    print_profile(table, columns, low, higher, [
        ("NUMSTOREPURCHASES", "Store purchases (average)", ".1f"),
        ("NUMCATALOGPURCHASES", "Catalog purchases (average)", ".1f"),
    ], limit=2)
    print_profile(table, columns, low, higher, HOUSEHOLD + [
        ("MNTTOTAL", "Recorded spending (average)", ",.0f"),
    ], limit=3)
    print("This group also bought less in stores and through the catalog. "
          "The records show lower buying activity across all three channels, "
          "but they do not explain what visitors came to the site to do. "
          "Visits and purchases may cover different periods, so these counts "
          "cannot give a conversion rate.")


if __name__ == "__main__":
    main()
