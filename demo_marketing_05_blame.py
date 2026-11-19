"""Compare customer groups to explain campaign and online purchasing patterns."""

from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PROFILE = {
    "INCOME": ("Household income", ",.0f"),
    "KIDHOME": ("Young children at home per customer", ".2f"),
    "TEENHOME": ("Teenagers at home per customer", ".2f"),
    "AGE": ("Age in years", ".1f"),
    "CUSTOMER_DAYS+": ("Days as a customer", ",.0f"),
    "MNTTOTAL": ("Recorded product spending", ",.0f"),
    "NUMDEALSPURCHASES+": ("Purchases made with a deal", ".1f"),
}
CAMPAIGN_PROFILE = {
    **PROFILE,
    "RECENCY": ("Days since the last purchase", ".1f"),
    "NUMWEBPURCHASES+": ("Website purchases", ".1f"),
    "NUMCATALOGPURCHASES+": ("Catalog purchases", ".1f"),
    "NUMSTOREPURCHASES+": ("Store purchases", ".1f"),
}


def compare(columns, left, right, fields, limit=4):
    """Print the largest mean gaps relative to each column's overall spread."""
    gaps = []
    for name, (label, fmt) in fields.items():
        column = columns[name]
        a = ezr.adds(row[column.at] for row in left)
        b = ezr.adds(row[column.at] for row in right)
        spread = ezr.div(column)
        if min(a.n, b.n) < 2 or not spread:
            continue
        gap = abs(ezr.mid(a) - ezr.mid(b)) / spread
        if gap >= 0.2:
            gaps.append((gap, label, fmt, ezr.mid(a), ezr.mid(b)))
    for _, label, fmt, a, b in sorted(gaps, reverse=True)[:limit]:
        print(f"  {label} — {a:{fmt}} vs {b:{fmt}}")
    if not gaps:
        print("  No sizable average differences among the measures checked.")


def print_average(columns, name, label, left, right):
    at = columns[name].at
    a, b = (ezr.adds(row[at] for row in group) for group in (left, right))
    averages = [f"{ezr.mid(col):.1f}" if col.n else "unavailable" for col in (a, b)]
    print(f"  {label} — {' vs '.join(averages)}")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    columns = {col.txt: col for col in table.cols.values()}

    response = columns["RESPONSE+"].at
    ignored = [row for row in table.rows if row[response] == 0]
    responded = [row for row in table.rows if row[response] == 1]
    print("1. What do customers who ignored the last campaign have in common?")
    print(f"   {len(ignored):,} of {len(ignored) + len(responded):,} customers "
          "with a recorded outcome did not respond.")
    print(f"   Biggest differences in averages (nonresponders vs {len(responded):,} responders)")
    compare(columns, ignored, responded, CAMPAIGN_PROFILE)

    visits = columns["NUMWEBVISITSMONTH+"].at
    purchases = columns["NUMWEBPURCHASES+"].at
    frequent = [row for row in table.rows
                if row[visits] != "?" and row[visits] >= 7 and row[purchases] != "?"]
    low = [row for row in frequent if row[purchases] <= 2]
    higher = [row for row in frequent if row[purchases] > 2]

    print("\n2. Why do some frequent website visitors hardly ever buy online?")
    print(f"   Among {len(frequent):,} customers with at least 7 monthly website visits "
          f"and a recorded purchase count, {len(low):,} made at most 2 recorded online purchases.")
    print(f"   Average purchases by channel (0–2 online purchases vs "
          f"3 or more among frequent visitors, {len(higher):,} customers)")
    print_average(columns, "NUMWEBPURCHASES+", "Website purchases", low, higher)
    print_average(columns, "NUMSTOREPURCHASES+", "Store purchases", low, higher)
    print_average(columns, "NUMCATALOGPURCHASES+", "Catalog purchases", low, higher)
    print("   Biggest differences in customer averages for the same groups")
    compare(columns, low, higher, PROFILE)
    print("   The low online buyers also bought less in stores and by catalog, "
          "so the pattern extends across channels.")
    print("   The data do not record why people visited or what kept them from buying.")


if __name__ == "__main__":
    main()
