"""Screen NASA93 effort records and compare each project with historical peers."""

from math import exp, isfinite, log, log2
from pathlib import Path
from statistics import median, quantiles

import ezr


PEER_COUNT = 5
EFFORT_FACTOR = 2


def positive_number(value):
    return isinstance(value, (int, float)) and isfinite(value) and value > 0


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    source = ezr.csv(str(path))
    header = next(source)
    project, size, effort = (header.index(name) for name in ("idX", "Kloc+", "Effort-"))

    print("1. Records to verify before using them in a budget estimate")
    valid = []
    for row in source:
        if positive_number(row[size]) and positive_number(row[effort]):
            valid.append(row)
        else:
            print(f"  Project {row[project]} has missing or invalid size or effort "
                  f"(size {row[size]}, effort {row[effort]}).")

    log_rates = [log(row[effort] / row[size]) for row in valid]
    lower_quartile, _, upper_quartile = quantiles(log_rates, n=4)
    spread = upper_quartile - lower_quartile
    low = exp(lower_quartile - 3 * spread)
    high = exp(upper_quartile + 3 * spread)
    print(f"  The historical screen flags effort below {low:.2f} or above "
          f"{high:.2f} staff-months per thousand lines of code.")

    flagged = set()
    for row in valid:
        rate = row[effort] / row[size]
        if rate < low or rate > high:
            flagged.add(row[project])
            print(f"  Project {row[project]} logged {row[effort]:,.1f} staff-months "
                  f"for {row[size]:g} thousand lines of code ({rate:.1f} staff-months "
                  "per thousand lines). Check the source record and units.")
    if not flagged:
        print("  No usable record crossed those limits.")
    print("  An unusual rate can also reflect real project conditions.")

    clean = [row for row in valid if row[project] not in flagged]
    table = ezr.Tbl([header, *clean])

    def distance(row, other):
        # Size and the recorded project ratings get equal weight.
        size_gap = min(1, abs(log2(row[size] / other[size])) / 2)
        return ezr.dist((size_gap, ezr.xdist(table, row, other)), 2)

    print("\n2. Projects that used far more or far less effort than their peers")
    print(f"  Each estimate uses the median of the {PEER_COUNT} closest other projects "
          "after scaling their effort to the project’s size.")
    print("  Peers are matched on code size and recorded project ratings. "
          "Records flagged above are kept out of the peer pool.")
    print(f"  Showing effort at least {EFFORT_FACTOR} times the estimate "
          f"or at most 1/{EFFORT_FACTOR} of it.")

    comparisons = []
    for row in valid:
        peers = sorted(
            (other for other in clean if other[project] != row[project]),
            key=lambda other: distance(row, other),
        )[:PEER_COUNT]
        if len(peers) < PEER_COUNT:
            continue
        expected = median(other[effort] * row[size] / other[size] for other in peers)
        comparisons.append((row[effort] / expected, row, expected, peers))

    for label, matches in (
        ("Far more effort", sorted(
            (item for item in comparisons if item[0] >= EFFORT_FACTOR),
            key=lambda item: -item[0],
        )),
        ("Far less effort", sorted(
            (item for item in comparisons if item[0] <= 1 / EFFORT_FACTOR),
            key=lambda item: item[0],
        )),
    ):
        print(f"\n  {label}")
        if not matches:
            print("    None met the reporting threshold.")
        for ratio, row, expected, peers in matches:
            peer_ids = ", ".join(str(other[project]) for other in peers)
            flag = " [verify record]" if row[project] in flagged else ""
            relative_effort = f"{ratio:.1f} times" if ratio >= 1 else f"{ratio:.0%} of"
            print(f"    Project {row[project]}{flag} used {row[effort]:,.1f} staff-months, "
                  f"{relative_effort} the peer estimate of {expected:,.1f} "
                  f"(peers {peer_ids}).")


if __name__ == "__main__":
    main()
