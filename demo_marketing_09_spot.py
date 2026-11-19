"""Flag questionable marketing records and unusually high or low spenders."""

from collections import defaultdict
from pathlib import Path
from statistics import median

import ezr
from demo_marketing_02_guess import NEIGHBORS, SIGNUP, neighbor_matches


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    source = ezr.csv(str(path))
    names = next(source)
    records = list(enumerate(source, start=1))
    income, children, teens = map(names.index, SIGNUP[:3])
    target = "MNTTOTAL"
    total = names.index(target)
    spending = [i for i, name in enumerate(names)
                if name.startswith("MNT") and not name.endswith("X")]
    incomes = [row[income] for _, row in records if row[income] != "?" and row[income] > 0]
    typical_income = median(incomes) if incomes else 0
    low, high = typical_income / 10, typical_income * 2

    print("Record 1 is the first customer row below the CSV header.")
    print("\nWhich records should we check for possible typos?")
    print(f"Check negative spending and income below {low:,.0f} or above {high:,.0f} "
          f"(one-tenth and twice the median positive income of {typical_income:,.0f}).")
    groups = defaultdict(list)
    flagged = missing = 0
    for record, row in records:
        value = row[income]
        reasons = []
        if value != "?" and (value <= 0 or value < low or value > high):
            reasons.append(f"unusual income {value:,}")
        for i in spending:
            if row[i] != "?" and row[i] < 0:
                label = "regular product spending" if names[i] == "MNTREGULARPRODS" else names[i]
                reasons.append(f"negative {label} ({row[i]:,})")
        if reasons:
            flagged += 1
            print(f"- Record {record:,} — " + ", ".join(reasons))
        elif "?" in (value, row[children], row[teens], row[total]):
            missing += 1
        else:
            groups[row[children], row[teens]].append((record, row))

    print(f"{flagged:,} of {len(records):,} records flagged. Check the original income "
          "and transaction records before making corrections.")

    print("\nWho spends far more or less than comparable customers?")
    peer_limit = NEIGHBORS - 1  # The shared matcher can return the customer itself.
    print(f"We use up to {peer_limit} other customers with the same numbers of children "
          "and teens at home, choosing the closest incomes within 20% of each "
          "customer's income. We use the middle spending amount as the benchmark.")
    print("We flag spending at least twice or at most half the benchmark, with a "
          "gap of at least 100 in recorded spending. Total spending uses the CSV's "
          "total, which excludes gold products.")
    above, below = [], []
    compared = 0
    for group in groups.values():
        for record, row, matches in neighbor_matches(names, group, group, SIGNUP[:1], target):
            peers = [past[total] for other, past in matches
                     if other != record
                     and abs(past[income] - row[income]) <= 0.2 * row[income]][:peer_limit]
            if len(peers) < 10:
                continue
            compared += 1
            benchmark = median(peers)
            actual = row[total]
            gap = actual - benchmark
            result = (abs(gap), record, row, benchmark, len(peers))
            if gap >= 100 and actual >= 2 * benchmark:
                above.append(result)
            elif gap <= -100 and actual <= benchmark / 2:
                below.append(result)

    too_few = len(records) - flagged - missing - compared
    print(f"Compared {compared:,} customers. Skipped {flagged:,} flagged records, "
          f"{missing:,} with missing comparison data, and {too_few:,} with fewer "
          "than 10 comparable customers.")
    for label, results, sign in (("Far more", above, 1), ("Far less", below, -1)):
        print(f"\n{label} — {len(results):,} customers (up to 10 largest gaps shown)")
        if results:
            print("Record | Income | Children/teens | Spent | Peer median | Gap | Peers")
        for gap, record, row, benchmark, count in sorted(
            results, key=lambda item: (-item[0], item[1])
        )[:10]:
            print(f"{record:>6,} | {row[income]:>6,} | {row[children]:>8}/{row[teens]} "
                  f"| {row[total]:>5,} | {benchmark:>11,.1f} | {sign * gap:>+8,.1f} | {count:>5}")


if __name__ == "__main__":
    main()
