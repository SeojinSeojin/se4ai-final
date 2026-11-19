"""Compare customers with their closest observed counterparts."""

from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PROFILE = {
    "INCOME": "recorded income",
    "AGE": "age in years",
    "KIDHOME": "children at home",
    "TEENHOME": "teenagers at home",
    "RECENCY": "days since last purchase",
    "CUSTOMER_DAYS": "days as a customer",
    "MNTWINES": "wine spending",
    "MNTFRUITS": "fruit spending",
    "MNTMEATPRODUCTS": "meat spending",
    "MNTFISHPRODUCTS": "fish spending",
    "MNTSWEETPRODUCTS": "sweets spending",
    "MNTGOLDPRODS": "gold product spending",
}


def deal_group(row, deals, channels):
    counts = [row[deals], *(row[at] for at in channels)]
    if "?" in counts:
        return "unusable"
    discounted, *channel_counts = counts
    total = sum(channel_counts)
    if total <= 0 or not 0 <= discounted <= total:
        return "unusable"
    if 2 * discounted == total:
        return "even"
    return "discount" if 2 * discounted > total else "full price"


def compare(title, table, focal, reference, outcome):
    print(f"\n{title}")
    print(f"Compared {len(focal):,} customers with {len(reference):,} possible matches.")
    if not focal or not reference:
        print("There are too few customers for this comparison.")
        return

    pairs = []
    for row in focal:
        distance, _, match = min(
            (ezr.xdist(table, row, candidate), index, candidate)
            for index, candidate in enumerate(reference)
        )
        pairs.append((distance, row, match))

    distance, row, match = min(pairs, key=lambda pair: pair[0])
    print(f"Closest pair has a profile gap of {distance:.3f} "
          f"(0 means identical, 1 means as far apart as the scale allows).")
    print(f"The typical closest-match gap was {median(p[0] for p in pairs):.3f}.")
    print(f"Closest pair: {outcome(row)} versus {outcome(match)}.")
    differences = [(col, row[col.at], match[col.at]) for col in table.x
                   if row[col.at] != match[col.at] or row[col.at] == "?"]
    for col, before, after in sorted(
        differences, key=lambda item: ezr.gap(*item), reverse=True
    ):
        before = "unknown" if before == "?" else f"{before:,}"
        after = "unknown" if after == "?" else f"{after:,}"
        print(f"  {PROFILE[col.txt]}: {before} versus {after}")
    if not differences:
        print("  Their recorded matching characteristics are identical.")

    shifts = []
    for col in table.x:
        values = [(a[col.at], b[col.at]) for _, a, b in pairs
                  if a[col.at] != "?" and b[col.at] != "?"]
        if values:
            scaled = median(ezr.norm(col, b) - ezr.norm(col, a) for a, b in values)
            shifts.append((abs(scaled), col.txt, median(b - a for a, b in values)))
    if shifts:
        _, name, change = max(shifts)
        if change:
            direction = "higher" if change > 0 else "lower"
            print(f"Across the matches, the clearest typical shift was in {PROFILE[name]}. "
                  f"The comparison customer was typically {abs(change):,} {direction}.")


def main():
    source = ezr.Tbl(ezr.csv(str(DATA)))
    columns = {name.rstrip("+-"): at for at, name in enumerate(source.names)
               if not name.endswith("X")}
    # Match on customer characteristics, excluding campaign results, deal
    # counts and their denominator, and totals derived from product spending.
    matching_columns = {columns[name]: name for name in PROFILE}
    header = [matching_columns.get(at, raw + "X") for at, raw in enumerate(source.names)]
    profile = ezr.Tbl([header, *source.rows])

    print("Each customer is matched to the most similar customer in the comparison "
          "group using household, income, age, tenure, recency and product spending.")
    print("A comparison customer can be used more than once. "
          "These are observed differences, so they do not show what will change behavior.")

    recency, response = (columns[name] for name in ("RECENCY", "RESPONSE"))
    inactive = [row for row in source.rows if row[recency] != "?" and row[recency] > 60]

    def response_summary(row):
        result = "responded" if row[response] == 1 else "did not respond"
        return f"{row[recency]} days since purchase, {result}"

    compare("1. Who still responds after more than 60 days without buying?",
            profile, [row for row in inactive if row[response] == 0],
            [row for row in inactive if row[response] == 1], response_summary)

    deals = columns["NUMDEALSPURCHASES"]
    channels = [columns[name] for name in
                ("NUMWEBPURCHASES", "NUMCATALOGPURCHASES", "NUMSTOREPURCHASES")]
    groups = {name: [] for name in ("discount", "full price", "even", "unusable")}
    for row in source.rows:
        groups[deal_group(row, deals, channels)].append(row)

    def deal_summary(row):
        total = sum(row[at] for at in channels)
        return f"{row[deals]} of {total} purchases on a deal ({row[deals] / total:.0%})"

    compare("2. What differs between mostly discount and mostly full-price shoppers?",
            profile, groups["discount"], groups["full price"], deal_summary)
    print("Full-price purchases are estimated as web, catalog and store purchases "
          "minus deal purchases. Mostly means more than half.")
    print(f"Excluded {len(groups['even']):,} customers with an even split and "
          f"{len(groups['unusable']):,} with unusable purchase counts.")


if __name__ == "__main__":
    main()
