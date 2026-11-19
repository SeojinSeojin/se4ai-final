"""Review suspect values and compare spending against similar households."""

from collections import defaultdict
from heapq import nsmallest
from pathlib import Path
from statistics import median, quantiles

import ezr
from demo_marketing_02_guess import fit


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    columns = {name: i for i, name in enumerate(source.names) if not name.endswith("X")}
    income, kids, teens, total = (
        columns[name] for name in ("INCOME", "KIDHOME", "TEENHOME", "MNTTOTAL")
    )
    spending = [(name, i) for name, i in columns.items() if name.startswith("MNT")]
    spending_labels = {"MNTREGULARPRODS": "regular-product spending",
                       "MNTTOTAL": "total spending"}
    records = list(enumerate(source.rows, 1))
    incomes = [row[income] for _, row in records if row[income] != "?"]
    q1, _, q3 = quantiles(incomes, n=4)
    spread = q3 - q1
    low, high = max(0, q1 - 1.5 * spread), q3 + 1.5 * spread

    print("1. Which records should we check for data errors?")
    print("Record numbers count from 1 after the CSV header.")
    print(f"Reported incomes range from {min(incomes):,} to {max(incomes):,}. "
          f"The income check flags values outside {low:,.0f} to {high:,.0f}, "
          "using the middle half of reported incomes to set the limits.")
    households = defaultdict(list)
    flagged = incomplete = income_flags = 0
    for number, row in records:
        issues = []
        if row[income] != "?" and not low <= row[income] <= high:
            income_flags += 1
            issues.append(f"unusual income ({row[income]:,})")
        issues.extend(f"negative {spending_labels.get(name, name)} ({row[i]:,})" for name, i in spending
                      if row[i] != "?" and row[i] < 0)
        if issues:
            flagged += 1
            print(f"  Record {number:,} — " + ", ".join(issues))
        elif any(row[i] == "?" for i in (income, kids, teens, total)):
            incomplete += 1
        else:
            households[row[kids], row[teens]].append((number, row))
    print(f"{flagged:,} records flagged, including {income_flags:,} for income. "
          "Check these against the original records or the spending calculation.")

    print("\n2. Who spends much more or less than similar households?")
    print("We use recorded total spending (MNTTOTAL). For each customer we take the "
          "median for up to 15 other customers with the same numbers of children and "
          "teens at home and the closest incomes within 10,000.")
    model = fit(source, [row for group in households.values() for _, row in group],
                {"INCOME"}, set())
    higher, lower = [], []
    compared = 0
    for group in households.values():
        for number, row in group:
            peers = nsmallest(
                15, (peer for peer_number, peer in group
                     if peer_number != number and abs(peer[income] - row[income]) <= 10_000),
                key=lambda peer: ezr.xdist(model, row, peer),
            )
            if len(peers) < 5:
                continue
            compared += 1
            typical = median(peer[total] for peer in peers)
            gap = row[total] - typical
            if abs(gap) >= max(100, typical / 2):
                results = higher if gap > 0 else lower
                results.append((abs(gap), number, row, typical, len(peers)))

    print(f"Compared {compared:,} of {len(records):,} records. Skipped {flagged:,} "
          f"flagged records, {incomplete:,} with missing comparison values and "
          f"{len(records) - flagged - incomplete - compared:,} with fewer than five peers.")
    print("A large gap is at least 100 spending units and at least 50% of the peer median.")
    for label, results in (("Much higher", higher), ("Much lower", lower)):
        print(f"{label} spending ({len(results):,} customers, up to 5 largest gaps shown)")
        for _, number, row, typical, count in sorted(results, reverse=True)[:5]:
            print(f"  Record {number:,} — spent {row[total]:,} vs {typical:,} for "
                  f"{count} peers ({row[total] - typical:+,}), income {row[income]:,}, "
                  f"children at home {row[kids]}, teens at home {row[teens]}")


if __name__ == "__main__":
    main()
