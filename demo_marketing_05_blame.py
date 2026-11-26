"""Describe campaign nonresponse and frequent browsing with few purchases."""

import csv
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PURCHASE_CHANNELS = (
    "NUMWEBPURCHASES+",
    "NUMCATALOGPURCHASES+",
    "NUMSTOREPURCHASES+",
)
MIN_WEB_VISITS = 7
MAX_FEW_PURCHASES = 5


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            yield {
                name: None if value == "?" else float(value) if name[0].isupper() else value
                for name, value in row.items()
                if not name.endswith("X")
            }


def typical(group, field, money=False):
    values = [row[field] for row in group if row[field] is not None]
    if not values:
        return "unavailable"
    value = median(values)
    formatted = f"{value:,.1f}".removesuffix(".0")
    return f"${formatted}" if money else formatted


def positive_share(group, field):
    values = [row[field] for row in group if row[field] is not None]
    if not values:
        return "unavailable"
    return f"{sum(value > 0 for value in values) / len(values):.0%}"


def main():
    customers = list(read_customers())
    ignored = [row for row in customers if row["RESPONSE+"] == 0]
    responded = [row for row in customers if row["RESPONSE+"] == 1]

    print("1. What do customers who ignored the last campaign have in common?")
    print(f"   {len(ignored):,} of {len(ignored) + len(responded):,} customers with a "
          f"recorded response did not accept the offer. {len(responded):,} accepted it.")
    print("   Compared with customers who accepted, they tended to:")
    print(f"   - Have gone longer since their last purchase "
          f"({typical(ignored, 'RECENCY')} vs {typical(responded, 'RECENCY')} days).")
    print(f"   - Have spent less overall "
          f"({typical(ignored, 'MNTTOTAL', money=True)} vs "
          f"{typical(responded, 'MNTTOTAL', money=True)}).")
    print(f"   - Have accepted earlier campaigns less often "
          f"({positive_share(ignored, 'ACCEPTEDCMPOVERALL')} vs "
          f"{positive_share(responded, 'ACCEPTEDCMPOVERALL')} accepted at least one).")
    print("   For the next mailing, test prioritizing recent buyers and past "
          "offer takers, with a small comparison group.")

    few, more = [], []
    for row in customers:
        visits = row["NUMWEBVISITSMONTH+"]
        counts = [row[field] for field in PURCHASE_CHANNELS]
        if visits is None or visits < MIN_WEB_VISITS or None in counts:
            continue
        group = few if sum(counts) <= MAX_FEW_PURCHASES else more
        group.append(row)

    print("\n2. Why do some people visit the website often but rarely buy?")
    print(f"   Among {len(few) + len(more):,} customers with {MIN_WEB_VISITS}+ "
          f"website visits in a month and known purchase counts, {len(few):,} "
          f"made {MAX_FEW_PURCHASES} or fewer recorded purchases across the website, "
          f"stores and catalog. The other {len(more):,} frequent visitors bought more.")
    print(f"   The low-purchase group had lower typical household income "
          f"({typical(few, 'INCOME', money=True)} vs "
          f"{typical(more, 'INCOME', money=True)}). That makes price or offer fit "
          "worth testing, alongside other possible explanations.")
    print(f"   They also made fewer store purchases "
          f"({typical(few, 'NUMSTOREPURCHASES+')} vs {typical(more, 'NUMSTOREPURCHASES+')} "
          f"typically) and catalog purchases ({typical(few, 'NUMCATALOGPURCHASES+')} "
          f"vs {typical(more, 'NUMCATALOGPURCHASES+')}). Those channels did little "
          "to make up for the low online purchase counts.")
    print("   The file gives visit and purchase counts. It cannot tell us what "
          "people browsed, where they stopped, or what kept them from buying.")
    print("\nTypical figures are medians. Comparisons use available values.")


if __name__ == "__main__":
    main()
