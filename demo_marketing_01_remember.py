"""Print a historical outreach shortlist and five behavior-based segments."""

import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

sys.dont_write_bytecode = True
import ezr


PURCHASE_CHANNELS = (
    "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+",
)
SEGMENTS = (
    ("Active wine regulars", "Feature wine releases and food pairings."),
    ("Active grocery regulars", "Lead with grocery staples and cross-sell wine."),
    ("Lapsed regulars", "Test a win-back offer on a small sample."),
    ("Active occasional shoppers", "Test a second-purchase offer by mail."),
    ("Lapsed occasional shoppers", "Give this group the lowest outreach priority."),
)


def profile(rows, column, percent=False):
    known = [row[column] for row in rows if row[column] != "?"]
    if not known:
        return "unknown"
    return f"{mean(known):.0%}" if percent else f"{mean(known):,.1f}"


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    at = {col.txt: col.at for col in source.cols.values()}
    names = [
        "Purchases+", "Tenure+", "Complaints-", "Response+", "Recency",
        "Wine", "Total spend",
    ]
    records = []
    for row in source.rows:
        channels = [row[at[name]] for name in PURCHASE_CHANNELS]
        purchases = "?" if "?" in channels else sum(channels)
        wine = row[at["MNTWINES"]]
        spend = row[at["MNTTOTAL"]]
        records.append([
            purchases, row[at["CUSTOMER_DAYS+"]], row[at["COMPLAIN-"]],
            row[at["RESPONSE+"]], row[at["RECENCY"]], wine, spend,
        ])

    purchases, tenure, complaints, response, recency, wine, spend = range(len(names))
    # Rank on the two continuous goals after applying the complaint requirement.
    goals = ezr.Tbl([names[:2], *(row[:2] for row in records)])
    eligible = [
        (line, row) for line, row in enumerate(records, start=2)
        if row[complaints] == 0 and "?" not in row[:2]
    ]
    eligible.sort(key=lambda pair: (
        ezr.ydist(goals, pair[1]), pair[1][response] != 1,
        pair[1][recency] if pair[1][recency] != "?" else float("inf"),
        pair[0],
    ))
    print(f"BEST CUSTOMERS FOR OUTREACH  |  {len(records):,} records")
    print(f"{len(eligible):,} had no recorded complaint and known tenure and purchase counts.")
    print("The list gives equal weight to tenure and purchase count. Past response,")
    print("then a more recent purchase, breaks ties. Counts add web, catalog and")
    print("store purchases. CSV line numbers identify records in this file.")
    print("Match these lines to your mailing list and confirm customer identities")
    print("before contact. Exact duplicate rows appear once in the shortlist.")
    print(f"{'CSV line':>8}  {'Purchases':>9}  {'Tenure (days)':>13}  "
          f"{'Last buy (days ago)':>19}  Last campaign")
    seen = set()
    for line, row in eligible:
        original = tuple(source.rows[line - 2])
        if original in seen:
            continue
        seen.add(original)
        answer = {1: "Accepted", 0: "Did not accept"}.get(row[response], "Unknown")
        print(f"{line:>8}  {row[purchases]:>9}  {row[tenure]:>13}  "
              f"{row[recency]:>19}  {answer}")
        if len(seen) == 10:
            break

    frequency_cut = median(row[purchases] for row in records if row[purchases] != "?")
    recency_cut = median(row[recency] for row in records if row[recency] != "?")
    groups = defaultdict(list)
    for row in records:
        if "?" in (row[purchases], row[recency]):
            groups[5].append(row)
        elif row[recency] > recency_cut:
            groups[2 if row[purchases] >= frequency_cut else 4].append(row)
        elif row[purchases] < frequency_cut:
            groups[3].append(row)
        elif "?" in (row[wine], row[spend]):
            groups[5].append(row)
        else:
            groups[0 if row[wine] * 2 > row[spend] else 1].append(row)

    print("\nCUSTOMER TYPES  |  Counts include every CSV record")
    print(f"Active means a purchase within {recency_cut:g} days. Regulars made "
          f"at least {frequency_cut:g} purchases.")
    print("Both cutoffs are dataset medians. Wine regulars spent more than half")
    print("of their recorded product spend on wine.")
    for index, (label, plan) in enumerate(
        (*SEGMENTS, ("Insufficient history", "Check the missing purchase or spend records."))
    ):
        rows = groups[index]
        if not rows:
            continue
        print(f"\n{label}  |  {len(rows):,} ({len(rows) / len(records):.0%})")
        print(f"  Averages: {profile(rows, purchases)} purchases, "
              f"{profile(rows, recency)} days since last purchase, "
              f"{profile(rows, spend)} recorded spend.")
        print(f"  Last campaign acceptance {profile(rows, response, percent=True)} "
              f"| complaint rate {profile(rows, complaints, percent=True)}")
        print(f"  Plan: {plan}")

    print("\nTenure and purchase history are signs of loyalty. Campaign acceptance")
    print("is historical. Test outreach before committing the full budget.")


if __name__ == "__main__":
    main()
