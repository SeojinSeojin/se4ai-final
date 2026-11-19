"""Explain two customer patterns using comparisons from the marketing file."""

from statistics import quantiles

import ezr
from demo_marketing_02_guess import CHANNELS, DATA
from demo_marketing_03_certify import compare
from demo_marketing_04_flow import RESPONSE


VISITS = "NUMWEBVISITSMONTH+"
WEB_PURCHASES = "NUMWEBPURCHASES+"


def describe(rows, group, measures):
    print("Group averages, first group versus second group")
    for label, column, fmt in measures:
        result = compare(rows, group, lambda row: row[column])
        if result:
            first, second, _, _, _, _ = result
            print(f"  {label}: {first:{fmt}} vs {second:{fmt}}")


def main():
    source = ezr.csv(DATA)
    header = next(source)
    rows = [dict(zip(header, row)) for row in source]

    campaign = [row for row in rows if row[RESPONSE] in (0, 1)]
    ignored = sum(row[RESPONSE] == 0 for row in campaign)
    print("1. What do customers who ignored the last campaign have in common?")
    print(f"{ignored:,} of {len(campaign):,} customers ({ignored / len(campaign):.1%}) "
          "had no recorded response.")
    print(f"Compare those {ignored:,} customers with the {len(campaign) - ignored:,} who responded.")
    describe(campaign, lambda row: row[RESPONSE] == 0, (
        ("Days since last purchase", "RECENCY", ".0f"),
        ("Earlier campaigns accepted", "ACCEPTEDCMPOVERALL", ".2f"),
        ("Wine spending", "MNTWINES", ",.0f"),
    ))

    print("On average, these customers had gone longer without buying, had accepted fewer "
          "earlier offers and had spent less on wine.")

    print("\n2. Why do some customers visit the website often but rarely buy online?")
    visits = [row[VISITS] for row in rows if row[VISITS] != "?"]
    cutoff = quantiles(visits, n=4, method="inclusive")[-1]
    frequent = [
        row for row in rows
        if "?" not in (row[VISITS], row[WEB_PURCHASES]) and row[VISITS] >= cutoff
    ]
    orders = [row[WEB_PURCHASES] for row in frequent]
    low_cutoff = quantiles(orders, n=4, method="inclusive")[0]

    def rarely_buys(row):
        return row[WEB_PURCHASES] <= low_cutoff

    low = sum(map(rarely_buys, frequent))
    print(f"Frequent visitors logged at least {cutoff:g} visits in a month "
          "(the upper-quarter cutoff, including ties).")
    print(f"Among these visitors, compare the {low:,} with {low_cutoff:g} or fewer "
          f"recorded web purchases (the lower-quarter cutoff, including ties) "
          f"with the {len(frequent) - low:,} who made more.")
    describe(frequent, rarely_buys, (
        ("Monthly web visits", VISITS, ".1f"),
        *((f"{label} purchases", column, ".1f") for label, column in CHANNELS),
        ("Income", "INCOME", ",.0f"),
    ))
    print("The two groups visited about as often. The low online buyers also bought less "
          "in stores and by catalog, and reported lower incomes on average. That points "
          "to lighter shopping across channels. The records do not show why individual "
          "customers browsed or what kept them from buying.")


if __name__ == "__main__":
    main()
