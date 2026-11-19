"""Flag questionable records and compare spending with similar households."""

from collections import defaultdict
from heapq import nsmallest
from math import exp, log
from pathlib import Path
from statistics import median, quantiles

import ezr
from demo_marketing_02_guess import NEIGHBORS


def check_records(names, records):
    income = names.index("INCOME")
    spending = [i for i, name in enumerate(names) if name.startswith("MNT")]
    regular, total, gold = (names.index(name) for name in
                            ("MNTREGULARPRODS", "MNTTOTAL", "MNTGOLDPRODS"))
    positive = [row[income] for row in records if row[income] != "?" and row[income] > 0]
    bounds = (0, float("inf"))
    if len(positive) >= 4:
        low, _, high = quantiles(map(log, positive))
        margin = 1.5 * (high - low)
        bounds = exp(low - margin), exp(high + margin)

    print("Which records should we check for typos?")
    print("CSV line numbers identify records. The export has no customer IDs.")
    print(f"  Income review range based on the spread of recorded incomes "
          f"on a percentage scale: {bounds[0]:,.0f} to {bounds[1]:,.0f}.")
    flagged = set()
    for row, lines in records.items():
        value = row[income]
        reasons = []
        if value != "?" and (value <= 0 or not bounds[0] <= value <= bounds[1]):
            reasons.append(f"unusual income {value:,}")
        for i in spending:
            if row[i] == "?" or row[i] >= 0:
                continue
            if i == regular and "?" not in (row[total], row[gold]):
                reasons.append(f"negative regular-product spend {row[i]:,} "
                               f"(total {row[total]:,}, gold products {row[gold]:,})")
            else:
                reasons.append(f"negative spending in {names[i]} ({row[i]:,})")
        if reasons:
            flagged.add(row)
            print(f"  Line {', '.join(map(str, lines))} | {', '.join(reasons)}")
    print(f"  {sum(len(records[row]) for row in flagged):,} lines to verify. "
          "Unusual incomes can be genuine. Compare negative values with the "
          "original spending records and check how regular-product spend is calculated.")
    return flagged


def compare_spending(names, records, flagged):
    income, kids, teens, total = (names.index(name) for name in
                                  ("INCOME", "KIDHOME", "TEENHOME", "MNTTOTAL"))
    households = defaultdict(list)
    skipped = 0
    for row in records:
        if row in flagged or any(row[i] == "?" for i in (income, kids, teens, total)):
            skipped += 1
        else:
            households[row[kids], row[teens]].append(row)

    print("\nWho spends much more or less than similar households?")
    print(f"  For each profile, compare recorded total spend with the median of up "
          f"to {NEIGHBORS} other profiles with the same numbers of children and teens "
          "at home. Use the closest incomes within 20% and require at least 10 peers.")
    print("  Identical records count once. Records flagged for review or missing a "
          "matching or spending value are left out.")
    higher, lower = [], []
    compared = 0
    for group in households.values():
        for row in group:
            def income_gap(peer):
                return abs(peer[income] - row[income])

            peers = nsmallest(
                NEIGHBORS, (peer for peer in group
                            if peer is not row and income_gap(peer) <= 0.2 * row[income]),
                key=income_gap,
            )
            if len(peers) < 10:
                skipped += 1
                continue
            compared += 1
            typical = median(peer[total] for peer in peers)
            spent = row[total]
            difference = spent - typical
            if difference >= 100 and spent >= 2 * typical:
                higher.append((difference, row, typical, len(peers)))
            elif difference <= -100 and 2 * spent <= typical:
                lower.append((-difference, row, typical, len(peers)))

    print(f"  Compared {compared:,} distinct profiles and skipped {skipped:,}. "
          "A large gap means at least 100 in recorded spending and at least twice "
          "or at most half the peer median.")
    for label, results in (("Spend much more", higher), ("Spend much less", lower)):
        print(f"\n  {label} ({len(results):,} profiles, showing up to 10 largest gaps)")
        for gap, row, typical, count in sorted(results, key=lambda result: -result[0])[:10]:
            lines = ", ".join(map(str, records[row]))
            print(f"    Line {lines} | income {row[income]:,} | "
                  f"children at home {row[kids]} | teens at home {row[teens]} | "
                  f"spent {row[total]:,} vs {typical:,g} typical among {count} peers "
                  f"| gap {gap:,g}")


def main():
    source = ezr.csv(str(Path(__file__).with_name("data") / "Marketing_Analytics.csv"))
    names = next(source)
    records = defaultdict(list)
    for line, row in enumerate(source, start=2):
        records[tuple(row)].append(line)

    flagged = check_records(names, records)
    compare_spending(names, records, flagged)


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
