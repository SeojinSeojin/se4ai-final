"""Screen NASA93 records and compare staff-months with similar projects."""

from collections import Counter
from itertools import chain
from math import isfinite, log, log2
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
ROBUST_CUTOFF = 3.5
PEER_COUNT = 5
EFFORT_FACTOR = 3


def main():
    rows = ezr.csv(str(DATA))
    names = next(rows)
    project_id, size, effort, defects = (
        names.index(name) for name in ("idX", "Kloc+", "Effort-", "Defects-")
    )
    records = list(enumerate(rows, start=2))
    ids = Counter(row[project_id] for _, row in records if row[project_id] != "?")

    def label(record):
        line, row = record
        return f"Project {row[project_id]} (CSV line {line})"

    print("1. Records to check for possible recording errors")
    print("A flag is a reason to check the original record.")
    usable = []
    flagged = False
    for record in records:
        _, row = record
        if ids[row[project_id]] > 1:
            print(f"  {label(record)}: project ID appears more than once.")
            flagged = True
        for at, description in ((size, "size"), (effort, "effort"), (defects, "defects")):
            value = row[at]
            if value != "?" and (not isfinite(value) or value < 0 or (at == size and value == 0)):
                print(f"  {label(record)}: invalid {description} value ({value}).")
                flagged = True
        if all(row[at] != "?" and isfinite(row[at]) and row[at] > 0 for at in (size, effort)):
            usable.append(record)

    def log_rate(record):
        row = record[1]
        return log(row[effort]) - log(row[size])

    rates = [log_rate(record) for record in usable]
    middle = median(rates)
    mad = median(abs(rate - middle) for rate in rates)
    rate_flags = set()
    print("  Effort check: extreme staff-months per 1,000 lines of code across the dataset.")
    for record, rate in zip(usable, rates):
        if abs(rate - middle) > ROBUST_CUTOFF * 1.4826 * mad:
            line, row = record
            rate_flags.add(line)
            flagged = True
            print(f"  {label(record)}: {row[effort]:,.1f} staff-months for "
                  f"{row[size]:g} thousand lines ({row[effort] / row[size]:.1f} per thousand).")
    if not flagged:
        print("  No records met the screening rules.")

    # Use ezr's input columns for similarity, and size as a separate eligibility gate.
    # Keep the raw rows for reporting, including the ignored project ID.
    tbl = ezr.Tbl(chain([names], (row for _, row in usable)))
    print("\n2. Projects with unusually high or low effort compared with similar projects")
    print(f"  Baseline: median effort per 1,000 lines among the {PEER_COUNT} closest projects")
    print("  by project ratings, within half to twice the size, scaled to the project's size.")
    print("  Records with extreme effort rates are scored but left out of peer baselines.")
    print(f"  Shown when actual effort is at least {EFFORT_FACTOR} times or at most "
          f"one-third of the peer estimate (staff-months).")

    results = []
    skipped = len(records) - len(usable)
    for record in usable:
        line, row = record
        candidates = [
            peer for peer in usable
            if peer[0] != line and peer[0] not in rate_flags
            and 0.5 <= peer[1][size] / row[size] <= 2
        ]
        if len(candidates) < PEER_COUNT:
            skipped += 1
            continue
        candidates.sort(key=lambda peer: (
            ezr.xdist(tbl, row, peer[1]),
            abs(log2(peer[1][size] / row[size])),
            peer[0],
        ))
        peers = candidates[:PEER_COUNT]
        expected = row[size] * median(other[effort] / other[size] for _, other in peers)
        ratio = row[effort] / expected
        results.append((ratio, record, expected, peers))

    for heading, matches in (
        ("More effort", sorted((r for r in results if r[0] >= EFFORT_FACTOR), reverse=True)),
        ("Less effort", sorted(r for r in results if r[0] <= 1 / EFFORT_FACTOR)),
    ):
        print(f"  {heading}:")
        if not matches:
            print("    None met the threshold.")
        for ratio, record, expected, peers in matches:
            peer_ids = ", ".join(f"{row[project_id]} (line {line})" for line, row in peers)
            print(f"    {label(record)}: {record[1][effort]:,.1f} actual vs. "
                  f"{expected:,.1f} estimated ({ratio:.2f} times the estimate). Peers: {peer_ids}.")
    print(f"  Compared {len(results)} of {len(records)} records. "
          f"{skipped} had missing or unusable values for size or effort, or too few peers.")


if __name__ == "__main__":
    main()
