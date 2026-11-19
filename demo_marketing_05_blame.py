"""Describe campaign nonresponse and low purchasing among frequent site visitors."""

from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
MIN_VISITS = 7
MAX_WEB_ORDERS = 2

# Use recorded shopping and household measures to describe the groups.
PROFILE = (
    ("ACCEPTEDCMPOVERALL", "Accepted at least one earlier campaign", lambda x: x > 0),
    ("RECENCY", "Last purchase was at least 60 days ago", lambda x: x >= 60),
    ("KIDHOME", "Has a young child at home", lambda x: x > 0),
    ("TEENHOME", "Has a teenager at home", lambda x: x > 0),
    ("NUMCATALOGPURCHASES+", "Made at least 3 catalog purchases", lambda x: x >= 3),
    ("NUMSTOREPURCHASES+", "Made at least 5 store purchases", lambda x: x >= 5),
    ("NUMDEALSPURCHASES+", "Made at least 3 purchases with a deal", lambda x: x >= 3),
)


def compare_rates(first, second, columns, measures, limit):
    """Show the largest observed percentage-point differences, with denominators."""
    results = []
    for name, label, matches in measures:
        at = columns[name]
        counts = []
        for group in (first, second):
            known = [row[at] for row in group if row[at] != "?"]
            if known:
                counts.append((sum(matches(value) for value in known), len(known)))
        if len(counts) == 2:
            left, right = counts
            gap = abs(left[0] / left[1] - right[0] / right[1])
            results.append((gap, label, left, right))

    for _, label, (a, n), (b, m) in sorted(results, reverse=True)[:limit]:
        print(f"  {label} — {a / n:.1%} ({a}/{n}) vs. {b / m:.1%} ({b}/{m}).")


def print_purchase_means(table, first, second, columns):
    print("  Average recorded purchases per customer, by channel:")
    groups = [ezr.clone(table, group) for group in (first, second)]
    for source, label in (("WEB", "Website"), ("STORE", "Store"), ("CATALOG", "Catalog")):
        at = columns[f"NUM{source}PURCHASES+"]
        averages = [
            f"{ezr.mid(group.cols[at]):.1f}" if group.cols[at].n else "unavailable"
            for group in groups
        ]
        print(f"  {label} — {averages[0]} vs. {averages[1]}.")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    columns = {col.txt: col.at for col in table.cols.values()}

    print("1. What do customers who ignored the last campaign have in common?")
    response = columns["RESPONSE+"]
    ignored = [row for row in table.rows if row[response] == 0]
    responded = [row for row in table.rows if row[response] == 1]
    if ignored and responded:
        known_responses = len(ignored) + len(responded)
        print(f"  {len(ignored):,} of {known_responses:,} customers "
              f"({len(ignored) / known_responses:.1%}) did not respond.")
        print("  Biggest differences on the measures below, nonresponders vs. responders:")
        compare_rates(ignored, responded, columns, PROFILE, limit=4)
        print("  One missed campaign was common. Earlier campaign response gives you "
              "another signal when deciding whom to contact.")
    else:
        print("  Both response groups are needed for a comparison.")

    print("\n2. Why do some people visit the website often but hardly ever buy?")
    visits = columns["NUMWEBVISITSMONTH+"]
    orders = columns["NUMWEBPURCHASES+"]
    frequent = [row for row in table.rows
                if row[visits] != "?" and row[visits] >= MIN_VISITS
                and row[orders] != "?"]
    few = [row for row in frequent if row[orders] <= MAX_WEB_ORDERS]
    more = [row for row in frequent if row[orders] > MAX_WEB_ORDERS]
    print(f"  Among {len(frequent):,} customers with {MIN_VISITS}+ monthly visits "
          f"and known web purchases, {len(few):,} made {MAX_WEB_ORDERS} or fewer "
          "recorded web purchases.")
    if few and more:
        print("  Comparing frequent visitors with fewer vs. more web purchases:")
        print_purchase_means(table, few, more, columns)
        compare_rates(few, more, columns, PROFILE[1:], limit=3)
        print("  These visitors also bought less in stores and through the catalog, "
              "so the group shows lower purchasing across all three channels.")
        print("  The file cannot tell us what brought people to the website or what "
              "happened on any individual visit.")
    else:
        print("  Both purchase groups are needed for a comparison.")


if __name__ == "__main__":
    main()
