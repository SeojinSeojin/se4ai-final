"""Screen NASA93 records and compare actual effort with similar projects."""

from collections import Counter
from math import exp, isfinite, log
from pathlib import Path
from statistics import quantiles

import ezr
from demo_marketing_02_guess import closest_customers
from demo_nasa93_06_justify import size_adjusted_median


def screen(records, project, size, effort):
    ids = Counter(row[project] for _, row in records)
    rates = {}
    for number, row in records:
        values = (row[size], row[effort])
        if all(isinstance(value, (int, float)) and isfinite(value) and value > 0
               for value in values):
            rates[number] = log(row[effort]) - log(row[size])
    low, high = -float("inf"), float("inf")
    print("Which records should Morgan check for possible entry errors?")
    if len(rates) >= 4:
        q1, _, q3 = quantiles(rates.values(), method="inclusive")
        spread = q3 - q1
        low, high = q1 - 3 * spread, q3 + 3 * spread
        print(f"  The archive's effort-for-size screen flags rates outside "
              f"{exp(low):.2f}–{exp(high):.2f} staff-months per 1,000 lines.")
    flagged = set()
    for number, row in records:
        reasons = []
        if number not in rates:
            reasons.append(f"missing or invalid size/effort ({row[size]}, {row[effort]})")
        elif not low <= rates[number] <= high:
            reasons.append(f"{row[effort]:,g} staff-months for {row[size]:g} thousand lines "
                           f"({exp(rates[number]):.2f} staff-months per 1,000 lines)")
        if row[project] == "?" or ids[row[project]] > 1:
            reasons.append("missing project ID" if row[project] == "?" else "repeated project ID")
        if reasons:
            flagged.add(number)
            print(f"  Project {row[project]} (record {number}) — " + "; ".join(reasons))
    print(f"  {len(flagged)} of {len(records)} records to verify against the source.")
    return flagged


def compare(source, records, flagged, project, size, effort):
    results = []
    compared = 0
    for number, row in records:
        if number in flagged:
            continue
        history = [peer for other, peer in records
                   if other != number and other not in flagged
                   and row[size] / 3 <= peer[size] <= row[size] * 3]
        if len(history) < 3:
            continue
        inputs = {col.txt for col in source.x if row[col.at] != "?"} | {"Kloc+"}
        _, _, peers = closest_customers(source.names, history, row, inputs, ("Effort-",))
        peers = peers[:10]
        typical = size_adjusted_median(peers, effort, size, row[size])
        compared += 1
        results.append((row[effort] / typical, number, row, typical, len(peers)))

    print("\nWhich projects used far more or far less effort than similar projects?")
    print("  For each project, we used 3 to 10 other projects within a factor of 3")
    print("  of its code size, choosing the closest by size and available planning ratings.")
    print("  Typical effort is the peers' median effort per 1,000 lines, scaled to")
    print("  the project's size. Records flagged for verification were set aside.")
    print(f"  Compared {compared} of {len(records)} records.")
    for title, group in (
        ("At least twice typical effort", sorted(
            (item for item in results if item[0] >= 2), key=lambda item: -item[0])),
        ("At most half typical effort", sorted(
            (item for item in results if item[0] <= 0.5), key=lambda item: item[0])),
    ):
        print(f"  {title}")
        if not group:
            print("    No qualifying projects.")
        for ratio, number, row, typical, count in group:
            print(f"    Project {row[project]} (record {number}) — {row[effort]:,.1f} actual "
                  f"vs. {typical:,.1f} typical staff-months ({ratio:.2f}×, {count} peers).")


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    project, size, effort = map(source.names.index, ("idX", "Kloc+", "Effort-"))
    records = list(enumerate(source.rows, 1))
    print("NASA93 software effort review\n"
          "Record numbers start at 1 after the CSV header.\n")
    flagged = screen(records, project, size, effort)
    compare(source, records, flagged, project, size, effort)


if __name__ == "__main__":
    main()
