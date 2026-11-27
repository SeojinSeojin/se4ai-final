"""Screen NASA project records and compare effort with similar projects."""

import csv
from math import exp, isfinite, log

from demo_marketing_09_spot import fences
from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, customers
from demo_nasa93_04_flow import PEER_COUNT, estimates, profile

FACTOR = 2


def main():
    records = list(customers(DATA))
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        ids = {line: row["idX"].strip()
               for line, row in enumerate(csv.DictReader(source), start=2)}

    def project(line):
        return f"Project {ids[line]} (CSV line {line})"

    print("1. Which records should Morgan check for possible typos?")
    valid, flagged = [], 0
    for line, row in records:
        issues = []
        for column, label in ((SIZE, "code size"), (EFFORT, "staff-months"),
                              (DEFECTS, "defect count")):
            value = row[column]
            if value is not None and (
                not isfinite(value) or value < 0 or (value == 0 and column != DEFECTS)
            ):
                issues.append(f"invalid {label} ({value:g})")
        if issues:
            print(f"  {project(line)} | {', '.join(issues)}")
            flagged += 1
        else:
            valid.append((line, row))

    rates = [log(row[EFFORT] / row[SIZE]) for _, row in valid
             if None not in (row[EFFORT], row[SIZE])]
    limits = tuple(map(exp, fences(rates, 3))) if len(rates) >= 2 else None
    if limits:
        low, high = limits
        print(f"  Checked for extreme effort per 1,000 lines, below {low:,.2f} or above "
              f"{high:,.2f} staff-months. These cutoffs use the middle half of recorded "
              "rates on a logarithmic scale.")
    eligible = []
    missing = 0
    for line, row in valid:
        size, effort = row[SIZE], row[EFFORT]
        if None in (size, effort):
            missing += 1
        elif limits and not low <= effort / size <= high:
            print(f"  {project(line)} | {effort:,.1f} staff-months for {size:,.2f} "
                  f"thousand lines ({effort / size:,.1f} staff-months per 1,000 lines)")
            flagged += 1
        else:
            eligible.append((line, row))
    print(f"{flagged} of {len(records)} records flagged. Verify flagged values against the original records.")

    print("\n2. Which projects used far more or far less effort than similar projects?")
    print(f"Each project is compared with the median effort of the {PEER_COUNT} other "
          "projects closest in code size with the same complexity rating.")
    print(f"Far more means at least {FACTOR:g} times the peer median. Far less means "
          f"at most {1 / FACTOR:.0%} of the peer median.")
    print(f"Excluded {flagged} flagged records and {missing} with missing size or effort.")

    more, less = [], []
    sparse = 0
    for line, row in eligible:
        history = [peer for other, peer in eligible if other != line]
        predictions, counts = estimates(profile(row), history)
        typical = predictions[0]
        if counts[0] < PEER_COUNT:
            sparse += 1
            continue
        actual = row[EFFORT]
        ratio = actual / typical
        if ratio >= FACTOR:
            more.append((ratio, line, actual, typical))
        elif ratio <= 1 / FACTOR:
            less.append((ratio, line, actual, typical))
    print(f"Skipped {sparse} projects with fewer than {PEER_COUNT} comparable records.")
    for heading, matches, descending in (("Far more", more, True), ("Far less", less, False)):
        print(f"\n{heading} effort ({len(matches)} projects)")
        for ratio, line, actual, typical in sorted(matches, key=lambda match: match[0],
                                                   reverse=descending):
            print(f"  {project(line)} | {actual:,.1f} staff-months vs. "
                  f"{typical:,.1f} for peers ({ratio:.2f}× peer median)")


if __name__ == "__main__":
    main()
