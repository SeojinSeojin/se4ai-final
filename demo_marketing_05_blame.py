"""Compare customer groups for two marketing questions."""
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
FREQUENT_VISITS = 7
FEW_WEB_PURCHASES = 2

PROFILE = {
    "ACCEPTEDCMPOVERALL": ("Earlier offers accepted per customer", ",.2f"),
    "MNTTOTAL": ("Recorded spending per customer", ",.0f"),
    "NUMCATALOGPURCHASES+": ("Catalog purchases per customer", ",.1f"),
    "RECENCY": ("Days since last purchase", ",.0f"),
    "CUSTOMER_DAYS+": ("Days as a customer", ",.0f"),
    "INCOME": ("Recorded income", ",.0f"),
    "KIDHOME": ("Young children at home", ",.2f"),
    "TEENHOME": ("Teenagers at home", ",.2f"),
    "NUMWEBPURCHASES+": ("Web purchases per customer", ",.1f"),
    "NUMSTOREPURCHASES+": ("Store purchases per customer", ",.1f"),
    "NUMDEALSPURCHASES+": ("Deal purchases per customer", ",.1f"),
    "NUMWEBVISITSMONTH+": ("Monthly website visits per customer", ",.1f"),
    "AGE": ("Age in years", ",.0f"),
}


def ranked_differences(table, left, right, columns, fields):
    """Rank mean gaps in units of the full dataset's standard deviation."""
    differences = []
    for field in fields:
        index = columns[field]
        a, b = left.cols[index], right.cols[index]
        spread = ezr.div(table.cols[index])
        if a.n and b.n and spread:
            gap = abs(ezr.mid(a) - ezr.mid(b)) / spread
            differences.append((gap, field))
    return [field for _, field in sorted(differences, reverse=True)]


def print_comparison(left, right, columns, fields):
    for field in fields:
        label, number_format = PROFILE[field]
        a, b = (group.cols[columns[field]] for group in (left, right))
        values = [format(ezr.mid(col), number_format) if col.n else "unknown"
                  for col in (a, b)]
        print(f"  {label}: {values[0]} vs {values[1]}")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    columns = {col.txt: col.at for col in table.cols.values()}
    response = columns["RESPONSE+"]
    visits = columns["NUMWEBVISITSMONTH+"]
    purchases = columns["NUMWEBPURCHASES+"]

    ignored = ezr.clone(table, [row for row in table.rows if row[response] == 0])
    responded = ezr.clone(table, [row for row in table.rows if row[response] == 1])
    recorded = len(ignored.rows) + len(responded.rows)

    print("1. What did customers who ignored the last campaign have in common?")
    if ignored.rows and responded.rows:
        print(f"  {len(ignored.rows):,} of {recorded:,} customers with a recorded "
              f"response ({len(ignored.rows) / recorded:.0%}) did not respond.")
        print("  Biggest differences in averages (nonresponders vs responders):")
        fields = ranked_differences(table, ignored, responded, columns, PROFILE)
        print_comparison(ignored, responded, columns, fields[:5])
        print("  For a limited mail and phone budget, test prioritizing recent "
              "buyers and customers who accepted earlier offers.")
    else:
        print("  Both response groups are needed for a comparison.")

    frequent = [row for row in table.rows
                if row[visits] != "?" and row[visits] >= FREQUENT_VISITS
                and row[purchases] != "?"]
    low = ezr.clone(table, [row for row in frequent
                            if row[purchases] <= FEW_WEB_PURCHASES])
    higher = ezr.clone(table, [row for row in frequent
                               if row[purchases] > FEW_WEB_PURCHASES])

    print("\n2. Why do frequent website visitors buy so little online?")
    print(f"  Among {len(frequent):,} customers with at least {FREQUENT_VISITS} "
          f"monthly visits and a known purchase count, {len(low.rows):,} "
          f"recorded {FEW_WEB_PURCHASES} or fewer web purchases.")
    if low.rows and higher.rows:
        print("  Group averages (frequent visitors with fewer vs more web purchases):")
        print_comparison(low, higher, columns, [
            "NUMWEBVISITSMONTH+", "NUMWEBPURCHASES+", "NUMSTOREPURCHASES+",
            "NUMCATALOGPURCHASES+", "MNTTOTAL", "INCOME",
        ])
        print("  They also bought less in stores and by catalog. That points to "
              "lower buying activity across all three channels.")
        print("  Their lower average income makes price sensitivity a possibility. "
              "The data cannot tell us why they visited or what stopped a purchase.")
        print("  Monthly visits and recorded purchases do not establish a per-visit "
              "conversion rate.")
    else:
        print("  Both purchase groups are needed for a comparison.")


if __name__ == "__main__":
    main()
