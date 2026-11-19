"""Compare customer groups for the last campaign and website activity."""

from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
FREQUENT_VISITS = 7
FEW_WEB_PURCHASES = 2


def mean(table, column):
    summary = table.cols[column]
    return ezr.mid(summary) if summary.n else None


def compare(label, first, second, format_spec):
    values = [
        "unavailable" if value is None else format(value, format_spec)
        for value in (first, second)
    ]
    print(f"  {label}: {values[0]} vs {values[1]}")


def prior_acceptance(table, columns):
    accepted = ezr.Num()
    for row in table.rows:
        flags = [row[column] for column in columns]
        if 1 in flags:
            ezr.add(accepted, 1)
        elif all(flag == 0 for flag in flags):
            ezr.add(accepted, 0)
    return ezr.mid(accepted) if accepted.n else None


def campaign_report(table, columns):
    response = columns["RESPONSE"]
    ignored, responded = (
        ezr.clone(table, [row for row in table.rows if row[response] == value])
        for value in (0, 1)
    )
    known = len(ignored.rows) + len(responded.rows)
    past_campaigns = [columns[f"ACCEPTEDCMP{number}"] for number in range(1, 6)]

    print("What do customers who ignored the last campaign have in common?")
    if not ignored.rows or not responded.rows:
        print("  There are too few recorded responses to compare both groups.")
        return
    print(f"  {len(ignored.rows):,} of {known:,} customers with a recorded outcome "
          f"({len(ignored.rows) / known:.0%}) did not accept the last campaign.")
    print("  Customers who ignored it compared with customers who accepted it")
    compare("Accepted at least one earlier campaign",
            prior_acceptance(ignored, past_campaigns),
            prior_acceptance(responded, past_campaigns), ".0%")
    for name, label, spec in (
        ("RECENCY", "Average days since last purchase", ".1f"),
        ("MNTTOTAL", "Average recorded spending (dataset units)", ",.0f"),
    ):
        compare(label, mean(ignored, columns[name]), mean(responded, columns[name]), spec)
    print("  For a small mail or phone test, start with recent buyers and past "
          "campaign responders. Keep a randomly selected group uncontacted "
          "to measure whether outreach generates extra purchases.")


def website_report(table, columns):
    visits = columns["NUMWEBVISITSMONTH"]
    purchases = columns["NUMWEBPURCHASES"]
    frequent = [
        row for row in table.rows
        if row[visits] != "?" and row[visits] >= FREQUENT_VISITS
        and row[purchases] != "?"
    ]
    low = ezr.clone(table, [row for row in frequent if row[purchases] <= FEW_WEB_PURCHASES])
    higher = ezr.clone(table, [row for row in frequent if row[purchases] > FEW_WEB_PURCHASES])

    print("\nWhy do some people visit the website a lot but hardly ever buy?")
    print(f"  Among {len(frequent):,} customers with at least {FREQUENT_VISITS} "
          f"web visits in a month and known purchase counts, {len(low.rows):,} "
          f"recorded {FEW_WEB_PURCHASES} or fewer web purchases.")
    if not low.rows or not higher.rows:
        print("  There are too few recorded purchases to compare both groups.")
        return
    print(f"  Frequent visitors with {FEW_WEB_PURCHASES} or fewer web purchases "
          "compared with frequent visitors who bought online more often")
    for name, label, spec in (
        ("NUMWEBVISITSMONTH", "Average monthly web visits", ".1f"),
        ("NUMWEBPURCHASES", "Average recorded web purchases", ".1f"),
        ("NUMSTOREPURCHASES", "Average recorded store purchases", ".1f"),
        ("NUMCATALOGPURCHASES", "Average recorded catalog purchases", ".1f"),
        ("INCOME", "Average recorded income (dataset units)", ",.0f"),
    ):
        compare(label, mean(low, columns[name]), mean(higher, columns[name]), spec)
    print("  These customers bought less in stores and through the catalog too. "
          "Their lower reported income makes price a possibility. Customer-level "
          "totals alone can't tell us whether price, browsing habits, or checkout "
          "problems explain why they bought less.")
    print("  Use visit counts alongside purchase history when deciding whom to contact.")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    columns = {col.txt.rstrip("+-"): col.at for col in table.cols.values()}
    campaign_report(table, columns)
    website_report(table, columns)


if __name__ == "__main__":
    main()
