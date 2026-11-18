"""Describe the customers who skipped the last offer or browse without buying much."""

from pathlib import Path
from statistics import quantiles

import ezr
from demo_marketing_03_certify import compare


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    columns = dict(zip(source.names, zip(*source.rows)))

    response = columns["RESPONSE+"]
    ignored, accepted = response.count(0), response.count(1)
    columns["AcceptedEarlier"] = [
        "?" if count == "?" else int(count > 0)
        for count in columns["ACCEPTEDCMPOVERALL"]
    ]

    print("What do customers who skipped the last campaign have in common?")
    print(f"  {ignored:,} of {ignored + accepted:,} customers with a recorded outcome "
          f"({ignored / (ignored + accepted):.0%}) did not accept the last offer.")
    print("  As a group, they had shopped less recently, spent less, and rarely "
          "accepted earlier offers.")
    print("  Customers who skipped the offer vs. customers who accepted it:")
    for field, label, percent in (
        ("AcceptedEarlier", "Accepted at least one earlier offer", True),
        ("RECENCY", "Average days since last purchase", False),
        ("MNTTOTAL", "Average total spending", False),
        ("MNTWINES", "Average wine spending", False),
    ):
        compare(columns, "RESPONSE+", lambda value: value == 0, field, label, percent)

    visits = columns["NUMWEBVISITSMONTH+"]
    web_purchases = columns["NUMWEBPURCHASES+"]
    frequent = quantiles([n for n in visits if n != "?"], method="inclusive")[2]
    low = quantiles([n for n in web_purchases if n != "?"], method="inclusive")[0]
    columns["LowWebPurchases"] = [
        int(purchases <= low)
        if "?" not in (visits_count, purchases) and visits_count >= frequent else "?"
        for visits_count, purchases in zip(visits, web_purchases)
    ]
    group = columns["LowWebPurchases"]
    low_count, higher_count = group.count(1), group.count(0)

    print("\nWhy do some customers visit the website often but buy so little?")
    print(f"  Frequent visitors made at least {frequent:g} website visits in a month. "
          f"Of the {low_count + higher_count:,} with recorded online purchases, "
          f"{low_count:,} made {low:g} or fewer in the recorded purchase counts.")
    print("  These cutoffs come from the upper quartile for visits and the lower "
          "quartile for online purchases across all customers.")
    print("  Among frequent visitors, averages for customers with few online "
          "purchases vs. those with more:")
    for field, label in (
        ("NUMSTOREPURCHASES+", "In-store purchases"),
        ("NUMCATALOGPURCHASES+", "Catalog purchases"),
        ("NUMDEALSPURCHASES+", "Purchases using a deal"),
        ("MNTTOTAL", "Total spending"),
    ):
        compare(columns, "LowWebPurchases", lambda value: value == 1, field, label)
    print("  They also bought less in stores and through the catalog, "
          "so the recorded shopping points to lighter buyers across channels.")
    print("  The records show shopping patterns. They cannot tell us why someone "
          "visited or what kept them from buying.")


if __name__ == "__main__":
    main()
