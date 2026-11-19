"""Compare customer groups for the last campaign and website activity."""

from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
FREQUENT_VISITS = 7
FEW_PURCHASES = 4
CHANNELS = {
    "NUMWEBPURCHASES+": "online",
    "NUMCATALOGPURCHASES+": "by catalog",
    "NUMSTOREPURCHASES+": "in store",
}
PROFILE = {
    "ACCEPTEDCMPOVERALL": ("earlier offers accepted", ",.2f"),
    "RECENCY": ("days since last purchase", ",.1f"),
    "INCOME": ("recorded income", ",.0f"),
    "KIDHOME": ("young children at home", ",.2f"),
    "TEENHOME": ("teenagers at home", ",.2f"),
    "CUSTOMER_DAYS+": ("days as a customer", ",.0f"),
    "AGE": ("age in years", ",.1f"),
}


def show_differences(left, right, columns, profile):
    """Rank average gaps relative to each field's spread in the comparison."""
    differences = []
    for name, (label, fmt) in profile.items():
        at = columns[name]
        a, b = left.cols[at], right.cols[at]
        if min(a.n, b.n) < 2:
            continue
        combined = ezr.adds(row[at] for row in left.rows + right.rows)
        if ezr.div(combined):
            gap = abs(ezr.mid(a) - ezr.mid(b)) / ezr.div(combined)
            differences.append((gap, label, fmt, a, b))

    for _, label, fmt, a, b in sorted(differences, reverse=True)[:3]:
        coverage = ""
        if a.n != len(left.rows) or b.n != len(right.rows):
            coverage = f" (recorded for {a.n:,} and {b.n:,} customers)"
        print(f"  - {label.capitalize()}: {ezr.mid(a):{fmt}} vs "
              f"{ezr.mid(b):{fmt}}{coverage}")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    columns = {col.txt: at for at, col in table.cols.items()}
    response = columns["RESPONSE+"]
    ignored = ezr.clone(table, [row for row in table.rows if row[response] == 0])
    responded = ezr.clone(table, [row for row in table.rows if row[response] == 1])
    known_response = len(ignored.rows) + len(responded.rows)

    print("1. What did customers who ignored the last campaign have in common?")
    print(f"   {len(ignored.rows):,} of {known_response:,} customers with a "
          f"recorded response ignored it ({len(ignored.rows) / known_response:.1%}).")
    print(f"   Biggest differences in averages, nonresponders vs "
          f"{len(responded.rows):,} responders:")
    show_differences(ignored, responded, columns, PROFILE)

    visits = columns["NUMWEBVISITSMONTH+"]
    channel_columns = [columns[name] for name in CHANNELS]
    few, more = [], []
    for row in table.rows:
        if row[visits] == "?" or row[visits] < FREQUENT_VISITS:
            continue
        purchases = [row[at] for at in channel_columns]
        if "?" not in purchases:
            group = few if sum(purchases) <= FEW_PURCHASES else more
            group.append(row)

    low_buyers, other_buyers = ezr.clone(table, few), ezr.clone(table, more)
    print("\n2. Why do some frequent website visitors hardly ever buy?")
    print(f"   Among {len(few) + len(more):,} customers with at least "
          f"{FREQUENT_VISITS} monthly website visits and complete purchase counts,")
    print(f"   {len(few):,} ({len(few) / (len(few) + len(more)):.1%}) made "
          f"{FEW_PURCHASES} or fewer recorded purchases across all three channels.")
    print(f"   Comparing those customers with the {len(more):,} frequent "
          f"visitors who bought more, average purchases were:")
    for name, label in CHANNELS.items():
        at = columns[name]
        print(f"  - {label.capitalize()}: {ezr.mid(low_buyers.cols[at]):.1f} vs "
              f"{ezr.mid(other_buyers.cols[at]):.1f}")
    print("   Biggest differences in their customer profiles, in the same order:")
    show_differences(low_buyers, other_buyers, columns, PROFILE)
    print("   The purchase counts describe buying across channels. The data has no")
    print("   visit-level detail on what people came for or where they stopped,")
    print("   so these patterns cannot establish why they bought less.")


if __name__ == "__main__":
    main()
