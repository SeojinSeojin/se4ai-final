"""Describe campaign nonresponders and frequent visitors who rarely buy online."""

from statistics import mean

import ezr
from demo_marketing_01_remember import CHANNELS, DATA
from demo_marketing_02_guess import RESPONSE
from demo_marketing_03_certify import compare


VISITS = "NUMWEBVISITSMONTH+"
WEB, CATALOG, STORE = CHANNELS


def profile(table, rows, group, cutoff, measures):
    """Print averages in the order of the two groups named in the introduction."""
    column = table.names.index
    for name, label, spec in measures:
        low, high = compare(rows, column(group), column(name), cutoff)
        if low and high:
            print(f"  {label} averaged {mean(low):{spec}} vs {mean(high):{spec}} "
                  f"({len(low):,} vs {len(high):,} customers with data).")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    column = table.names.index
    response = column(RESPONSE)
    recorded = [row for row in table.rows if row[response] in (0, 1)]
    ignored = sum(row[response] == 0 for row in recorded)

    print("What do customers who ignored the last campaign have in common?")
    print(f"  {ignored:,} of {len(recorded):,} customers ({ignored / len(recorded):.0%}) "
          "had no recorded response. Here is how they compare with responders.")
    profile(table, recorded, RESPONSE, 1, (
        ("RECENCY", "Days since last purchase", ".0f"),
        ("MNTWINES", "Wine spending", ".0f"),
        ("ACCEPTEDCMPOVERALL", "Number of earlier campaigns accepted", ".2f"),
    ))

    visits, web = column(VISITS), column(WEB)
    frequent = [row for row in table.rows
                if row[visits] != "?" and row[visits] >= 7 and row[web] != "?"]
    rare = sum(row[web] <= 2 for row in frequent)

    print("\nWhy do some people visit the website a lot but hardly ever buy?")
    print(f"  Among {len(frequent):,} customers with at least 7 website visits per month, "
          f"{rare:,} ({rare / len(frequent):.0%}) recorded 0 to 2 online purchases.")
    print("  The comparison group also visited at least 7 times per month and made "
          "3 or more online purchases.")
    profile(table, frequent, WEB, 3, (
        (VISITS, "Monthly website visits", ".1f"),
        (STORE, "In-store purchases", ".1f"),
        (CATALOG, "Catalog purchases", ".1f"),
        ("MNTTOTAL", "Total spending", ".0f"),
    ))
    print("  They also bought less through stores and catalogs, which points to "
          "lighter shopping overall. The records do not capture why customers visited "
          "or what kept them from buying.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
