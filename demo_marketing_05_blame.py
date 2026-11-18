"""Describe campaign nonresponse and buying among frequent website visitors."""

import csv
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
FREQUENT_VISITS = 7
FEW_WEB_PURCHASES = 2


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        return [
            {
                name.rstrip("+-"): (
                    None if value.strip() in {"", "?"}
                    else float(value) if name[0].isupper()
                    else value.strip()
                )
                for name, value in row.items()
                if not name.endswith("X")
            }
            for row in csv.DictReader(source)
        ]


def typical(customers, field):
    values = [row[field] for row in customers if row[field] is not None]
    return f"{median(values):,.1f}".removesuffix(".0") if values else "unavailable"


def share_with_zero(customers, field):
    values = [row[field] for row in customers if row[field] is not None]
    return f"{values.count(0) / len(values):.0%}" if values else "unavailable"


def compare(first, second, fields):
    for label, field in fields:
        print(f"  {label} (median) — {typical(first, field)} vs {typical(second, field)}")


def main():
    customers = load_customers()
    ignored = [row for row in customers if row["RESPONSE"] == 0]
    responded = [row for row in customers if row["RESPONSE"] == 1]
    print("1. What do customers who ignored the last campaign have in common?")
    if ignored and responded:
        print(f"  {len(ignored):,} of {len(ignored) + len(responded):,} customers "
              "with a recorded outcome did not respond.")
        print("  Comparing nonresponders with responders:")
        print("  Never accepted any of the five earlier campaigns — "
              f"{share_with_zero(ignored, 'ACCEPTEDCMPOVERALL')} vs "
              f"{share_with_zero(responded, 'ACCEPTEDCMPOVERALL')}")
        compare(ignored, responded, [
            ("Days since last purchase", "RECENCY"),
            ("Recorded total spend", "MNTTOTAL"),
            ("Catalog purchases", "NUMCATALOGPURCHASES"),
        ])
        print("  For a limited mail or phone budget, prior campaign acceptance "
              "and recent buying are useful starting points for a targeting test.")
    else:
        print("  Both recorded response groups are needed to make this comparison.")

    print("\n2. Why do some people visit the website often but rarely buy?")
    frequent = [
        row for row in customers
        if row["NUMWEBVISITSMONTH"] is not None
        and row["NUMWEBVISITSMONTH"] >= FREQUENT_VISITS
        and row["NUMWEBPURCHASES"] is not None
    ]
    few = [row for row in frequent if row["NUMWEBPURCHASES"] <= FEW_WEB_PURCHASES]
    more = [row for row in frequent if row["NUMWEBPURCHASES"] > FEW_WEB_PURCHASES]
    if few and more:
        print(f"  Among {len(frequent):,} customers with at least {FREQUENT_VISITS} "
              f"monthly visits, {len(few):,} ({len(few) / len(frequent):.0%}) "
              f"had {FEW_WEB_PURCHASES} or fewer recorded web purchases.")
        print("  Comparing those customers with frequent visitors who bought online more:")
        compare(few, more, [
            ("Monthly website visits", "NUMWEBVISITSMONTH"),
            ("Web purchases", "NUMWEBPURCHASES"),
            ("Store purchases", "NUMSTOREPURCHASES"),
            ("Catalog purchases", "NUMCATALOGPURCHASES"),
            ("Recorded total spend", "MNTTOTAL"),
            ("Reported household income", "INCOME"),
        ])
        print("  Lower spending and fewer purchases in other channels point to "
              "lighter shoppers overall. Lower income makes price sensitivity "
              "one possibility. The records do not show what motivated the visits "
              "or whether shoppers had trouble checking out.")
        print("  Use purchase history alongside website visits when choosing whom to call or mail.")
    else:
        print("  Both purchase groups are needed among frequent visitors to make this comparison.")


if __name__ == "__main__":
    main()
