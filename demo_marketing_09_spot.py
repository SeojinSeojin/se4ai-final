"""Flag questionable entries and spending that stands out among similar households."""

from collections import defaultdict
from statistics import median, quantiles

import ezr
from demo_marketing_01_remember import DATA
from demo_marketing_02_guess import NEIGHBORS, nearest
from demo_marketing_03_certify import known_values


INCOME_TOLERANCE = 0.20
MIN_PEERS = 10


def main():
    names, *rows = ezr.csv(str(DATA))
    columns = {name: at for at, name in enumerate(names)}
    income, kids, teens, total = (columns[name] for name in
                                  ("INCOME", "KIDHOME", "TEENHOME", "MNTTOTAL"))
    spending = [(name, at) for name, at in columns.items()
                if name.startswith("MNT") and not name.endswith("X")]
    incomes = known_values(rows, income)
    middle = median(incomes)
    deviation = median(abs(value - middle) for value in incomes)
    low, high = middle - 3 * deviation, middle + 3 * deviation

    print("Which records should we check for possible typos?")
    print(f"  Income outside {low:,.0f} to {high:,.0f} is unusual here. "
          "The range uses the median plus or minus three times the typical absolute gap from it.")
    print("  Negative spending also gets flagged for review.")
    groups = defaultdict(dict)
    flagged = negative = incomplete = 0
    for line, row in enumerate(rows, start=2):
        earnings = row[income]
        reasons = []
        if earnings != "?" and (earnings <= 0 or not low <= earnings <= high):
            reasons.append(f"unusual income ({earnings:,})")
        negatives = [f"{name} = {row[at]:,}" for name, at in spending
                     if row[at] != "?" and row[at] < 0]
        if negatives:
            negative += 1
            reasons.append("negative spending (" + ", ".join(negatives) + ")")
        if reasons:
            flagged += 1
            print(f"  CSV line {line} — " + ", ".join(reasons))
        elif "?" in (earnings, row[kids], row[teens], row[total]):
            incomplete += 1
        else:
            groups[row[kids], row[teens]].setdefault(tuple(row), []).append(line)
    print(f"  {flagged} of {len(rows):,} records flagged, including {negative} with negative spending.")

    print("\nWho spends far more or less than similar households?")
    print("  We compare recorded total spending with the closest incomes within 20%, "
          "among households with the same numbers of young children and teens.")
    print(f"  Each comparison uses {MIN_PEERS} to {NEIGHBORS} peers, leaves out the customer and counts "
          "identical records once. Flagged and incomplete records are excluded.")
    print("  We show customers in the top or bottom tenth of peer spending who also "
          "spend at least twice or at most half the peer median.")

    results = {"More": [], "Less": []}
    skipped = 0
    for (children, teenagers), records in groups.items():
        for row, lines in records.items():
            earnings, actual = row[income], row[total]
            peers = [other for other in records if other != row
                     and abs(other[income] - earnings) <= INCOME_TOLERANCE * earnings]
            if len(peers) < MIN_PEERS:
                skipped += 1
                continue
            _, nearby = nearest(names, peers, row, ("INCOME",), ("MNTTOTAL",))
            amounts = [peers[neighbor[-1]][total] for neighbor in nearby]
            typical = median(amounts)
            bands = quantiles(amounts, n=10, method="inclusive")
            detail = (abs(actual - typical), lines, actual, typical, len(amounts),
                      earnings, children, teenagers)
            if actual >= bands[-1] and actual >= 2 * typical and actual > typical:
                results["More"].append(detail)
            elif actual <= bands[0] and 2 * actual <= typical and actual < typical:
                results["Less"].append(detail)

    print(f"  Skipped {incomplete} incomplete rows and {skipped} distinct records with too few peers.")
    for label, matches in results.items():
        print(f"\n  {label} spending ({len(matches)} distinct records)")
        for _, lines, actual, typical, count, earnings, children, teenagers in sorted(
                matches, key=lambda item: (-item[0], item[1][0])):
            line_ids = ", ".join(map(str, lines))
            print(f"    CSV line(s) {line_ids} — spent {actual:,} vs. peer median {typical:,} "
                  f"({count} peers, income {earnings:,}, young children {children}, teens {teenagers})")


if __name__ == "__main__":
    main()
