"""Compare customer groups using the retailer's campaign and shopping records."""

from pathlib import Path
from statistics import median

import ezr


def known_values(rows, column):
    return [row[column.at] for row in rows if row[column.at] != "?"]


def compare(left, right, column, label, positive=False):
    groups = [known_values(rows, column) for rows in (left, right)]
    numbers = []
    for values in groups:
        if not values:
            numbers.append("unavailable")
        elif positive:
            share = ezr.mid(ezr.adds(value > 0 for value in values))
            numbers.append(f"{share:.1%}")
        else:
            numbers.append(f"{median(values):,.0f}")
    print(f"  {label}: {numbers[0]} vs {numbers[1]}")


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    cols = {col.txt: col for col in table.cols.values()}

    response = cols["RESPONSE+"].at
    ignored = [row for row in table.rows if row[response] == 0]
    replied = [row for row in table.rows if row[response] == 1]
    known_responses = len(ignored) + len(replied)

    print("1. What do customers who ignored the last campaign have in common?")
    print(f"  {len(ignored):,} of {known_responses:,} customers with a recorded "
          f"outcome did not respond ({len(ignored) / known_responses:.1%}).")
    print(f"  Nonresponders ({len(ignored):,}) vs responders ({len(replied):,}):")
    for key, label, positive in [
        ("ACCEPTEDCMPOVERALL", "Accepted any earlier campaign", True),
        ("KIDHOME", "Have a young child at home", True),
        ("TEENHOME", "Have a teenager at home", True),
        ("RECENCY", "Typical days since last purchase", False),
        ("MNTTOTAL", "Typical recorded spending", False),
    ]:
        compare(ignored, replied, cols[key], label, positive)
    print("  Nonresponders were much less likely to have accepted an earlier offer, "
          "and their last purchase was typically further in the past.")
    print("  For the limited mail and phone budget, start with past campaign "
          "acceptance and recent buying activity as signals to test.")

    visit_col = cols["NUMWEBVISITSMONTH+"].at
    web_col = cols["NUMWEBPURCHASES+"].at
    frequent = [
        row for row in table.rows
        if row[visit_col] != "?" and row[web_col] != "?" and row[visit_col] >= 7
    ]
    low = [row for row in frequent if row[web_col] <= 2]
    higher = [row for row in frequent if row[web_col] > 2]

    print()
    print("2. Why do some frequent website visitors hardly ever buy online?")
    print(f"  Among {len(frequent):,} customers with at least 7 website visits "
          f"in a month and a known online purchase count, {len(low):,} "
          f"({len(low) / len(frequent):.1%}) recorded 0–2 online purchases.")
    print(f"  Frequent visitors with 0–2 online purchases ({len(low):,}) "
          f"vs 3 or more ({len(higher):,}):")
    for key, label, positive in [
        ("NUMWEBVISITSMONTH+", "Typical monthly website visits", False),
        ("NUMSTOREPURCHASES+", "Typical store purchases", False),
        ("NUMCATALOGPURCHASES+", "Typical catalog purchases", False),
        ("MNTTOTAL", "Typical recorded spending", False),
        ("INCOME", "Typical recorded income", False),
    ]:
        compare(low, higher, cols[key], label, positive)
    print("  Typical values are medians among customers with a recorded value.")
    print("  Low online buyers also bought less in stores and by catalog. "
          "Heavy browsing can coexist with light buying across all channels.")
    print("  The records show shopping patterns. To learn why people browse "
          "without buying, we would need evidence about individual visits.")


if __name__ == "__main__":
    main()
