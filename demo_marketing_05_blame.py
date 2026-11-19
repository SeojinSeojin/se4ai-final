"""Describe campaign nonresponse and low online purchasing in the retailer data."""

from math import sqrt
from pathlib import Path
from statistics import median

import ezr


def describe(rows, comparison, features):
    """Print the largest differences, scaled by the spread in both groups."""
    contrasts = []
    for label, measure, fmt in features:
        left = [value for row in rows if (value := measure(row)) != "?"]
        right = [value for row in comparison if (value := measure(row)) != "?"]
        if min(len(left), len(right)) < 2:
            continue
        a, b = ezr.adds(left), ezr.adds(right)
        spread = sqrt((ezr.div(a)**2 + ezr.div(b)**2) / 2)
        if spread:
            score = abs(ezr.mid(a) - ezr.mid(b)) / spread
            values = (ezr.mid(a), ezr.mid(b)) if fmt == ".0%" else (
                median(left), median(right)
            )
            if format(values[0], fmt) != format(values[1], fmt):
                contrasts.append((score, label, values, fmt))

    for _, label, (first, second), fmt in sorted(contrasts, reverse=True)[:4]:
        print(f"  {label}: {first:{fmt}} vs {second:{fmt}}")


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    columns = {column.txt.rstrip("+-"): column.at for column in table.cols.values()}

    def field(name):
        return lambda row: row[columns[name]]

    def prior_acceptance(row):
        value = field("ACCEPTEDCMPOVERALL")(row)
        return "?" if value == "?" else int(value > 0)

    profile = [
        ("Household income (median)", field("INCOME"), ",.0f"),
        ("Days since last purchase (median)", field("RECENCY"), ".0f"),
        ("Recorded total spending (median)", field("MNTTOTAL"), ",.0f"),
        ("Children at home (median)", field("KIDHOME"), ".0f"),
        ("Teens at home (median)", field("TEENHOME"), ".0f"),
        ("Customer tenure in days (median)", field("CUSTOMER_DAYS"), ",.0f"),
    ]

    response = field("RESPONSE")
    ignored = [row for row in table.rows if response(row) == 0]
    accepted = [row for row in table.rows if response(row) == 1]
    print("What do customers who ignored the last campaign have in common?")
    print(f"  {len(ignored):,} of {len(ignored) + len(accepted):,} customers with a"
          f" recorded response did not accept ({len(ignored) / (len(ignored) + len(accepted)):.0%}).")
    print("  Biggest differences among the customer traits checked, compared with accepters:")
    describe(ignored, accepted, profile + [
        ("Accepted at least one earlier campaign", prior_acceptance, ".0%"),
    ])

    visits, purchases = field("NUMWEBVISITSMONTH"), field("NUMWEBPURCHASES")
    frequent = [
        row for row in table.rows
        if visits(row) != "?" and visits(row) >= 7 and purchases(row) != "?"
    ]
    low = [row for row in frequent if purchases(row) <= 2]
    higher = [row for row in frequent if purchases(row) > 2]

    print("\nWhy do some frequent website visitors hardly ever buy online?")
    print(f"  Of {len(frequent):,} customers with 7+ monthly website visits and a known"
          f" online purchase count, {len(low):,} ({len(low) / len(frequent):.0%})"
          " recorded 0–2 online purchases.")
    print("  Biggest differences among the traits checked, compared with frequent"
          " visitors who recorded 3+ online purchases:")
    describe(low, higher, profile)
    for channel in ("STORE", "CATALOG"):
        measure = field(f"NUM{channel}PURCHASES")
        counts = [
            median(measure(row) for row in group if measure(row) != "?")
            for group in (low, higher)
        ]
        print(f"  {channel.title()} purchases (median): {counts[0]:g} vs {counts[1]:g}")

    print("  This group also bought less in stores and through the catalog."
          " The pattern points to lighter buying across channels.")
    print("  These are customer-level patterns. The file cannot tell us what people"
          " came to do, where they stopped, or why they bought less online."
          " Monthly visits and recorded purchase counts do not give a per-visit"
          " conversion rate.")


if __name__ == "__main__":
    main()
