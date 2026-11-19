"""Compare customer groups for the retailer's two marketing questions."""

from math import sqrt
from pathlib import Path

import ezr


PROFILE_FIELDS = {
    "INCOME": "Income",
    "KIDHOME": "Children at home",
    "TEENHOME": "Teenagers at home",
    "RECENCY": "Days since last purchase",
    "AGE": "Age",
    "CUSTOMER_DAYS+": "Days as a customer",
}

CAMPAIGN_FIELDS = {
    **PROFILE_FIELDS,
    "MNTTOTAL": "Total recorded spending",
    "NUMWEBPURCHASES+": "Online purchases",
    "NUMSTOREPURCHASES+": "Store purchases",
    "NUMCATALOGPURCHASES+": "Catalog purchases",
    "NUMWEBVISITSMONTH+": "Website visits per month",
    "ACCEPTEDCMPOVERALL": "Earlier campaigns accepted",
}

WEB_FIELDS = {
    **PROFILE_FIELDS,
    "NUMSTOREPURCHASES+": "Store purchases",
    "NUMCATALOGPURCHASES+": "Catalog purchases",
    "NUMDEALSPURCHASES+": "Purchases made with a deal",
}


def comparisons(table, group, reference, fields):
    """Rank mean differences by their size relative to within-group variation."""
    group_table = ezr.clone(table, group)
    reference_table = ezr.clone(table, reference)
    results = []
    for name, label in fields.items():
        at = table.names.index(name)
        left, right = group_table.cols[at], reference_table.cols[at]
        if min(left.n, right.n) < 2:
            continue
        spread = sqrt(
            (left.m2 + right.m2) / (left.n + right.n - 2)
        )
        difference = abs(ezr.mid(left) - ezr.mid(right))
        score = difference / spread if spread else (float("inf") if difference else 0)
        if score >= 0.2:
            results.append((score, label, ezr.mid(left), ezr.mid(right)))

    if not results:
        print("  No sizable average differences on the measures checked.")
    for _, label, left, right in sorted(results, reverse=True)[:5]:
        print(f"   - {label} averaged {left:,.2f} vs {right:,.2f}.")


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    response = table.names.index("RESPONSE+")
    visits = table.names.index("NUMWEBVISITSMONTH+")
    online = table.names.index("NUMWEBPURCHASES+")

    ignored = [row for row in table.rows if row[response] == 0]
    responded = [row for row in table.rows if row[response] == 1]
    print("1. What do customers who ignored the last campaign have in common?")
    print(f"   {len(ignored):,} of {len(ignored) + len(responded):,} customers "
          "with a recorded response did not accept it.")
    print(f"   Largest differences in averages (nonresponders vs {len(responded):,} responders):")
    comparisons(table, ignored, responded, CAMPAIGN_FIELDS)
    print("   Nonresponders had accepted fewer earlier offers, spent less, and had gone longer "
          "since their last purchase.")

    frequent = [
        row for row in table.rows
        if row[visits] != "?" and row[visits] >= 7 and row[online] != "?"
    ]
    few = [row for row in frequent if row[online] <= 2]
    more = [row for row in frequent if row[online] > 2]
    print("\n2. Why do some frequent website visitors hardly ever buy online?")
    print(f"   {len(few):,} of {len(frequent):,} customers with at least 7 website visits "
          "per month recorded 0–2 online purchases.")
    print(f"   Largest differences in averages (0–2 vs 3+ online purchases, "
          f"among frequent visitors, {len(more):,} in the 3+ group):")
    comparisons(table, few, more, WEB_FIELDS)
    print("   Frequent visitors who rarely bought online also bought less in stores "
          "and through the catalog, suggesting lower buying activity across channels.")
    print("   These customer records show associations. They cannot tell us what "
          "shoppers came to do or what kept them from checking out.")
    print("   The purchase counts and monthly visits do not establish a per-visit conversion rate.")


if __name__ == "__main__":
    main()
