"""Screen NASA project records and compare effort with similar projects."""

from math import log2
from statistics import median

import ezr
from demo_marketing_09_spot import income_limits, number
from demo_nasa93_01_remember import DATA


def review(rows, project, size, effort, defects):
    valid = [row for row in rows if all(number(row[at]) and row[at] > 0
                                        for at in (size, effort))]
    low, high = income_limits(row[effort] / row[size] for row in valid)
    flagged = set()
    print("Which records should we check for possible typos?")
    print("Check the original size, effort units, and decimal placement for flagged projects.")
    print("Unusual effort per thousand lines can also reflect real project differences.")
    if high < float("inf"):
        print(f"The historical screening range is {low:.2f} to {high:.2f} "
              "staff-months per thousand lines.")
    for row in rows:
        issues = []
        for at, label, minimum in ((size, "size", 1), (effort, "effort", 1),
                                   (defects, "defect count", 0)):
            value = row[at]
            if value != "?" and (not number(value) or value < 0
                                 or (minimum and value == 0)):
                issues.append(f"invalid {label} ({value})")
        if row in valid:
            rate = row[effort] / row[size]
            if not low <= rate <= high:
                issues.append(f"{row[effort]:,.1f} staff-months for {row[size]:,.2f} "
                              f"thousand lines ({rate:.1f} staff-months per thousand lines)")
        if issues:
            flagged.add(row[project])
            print(f"  Project {row[project]} — " + ", ".join(issues))
    print(f"{len(flagged)} of {len(rows)} projects flagged.")
    return valid, flagged


def compare(table, rows, flagged, project, size, effort):
    comparisons = []
    for row in rows:
        peers = [other for other in rows if other is not row
                 and row[size] / 2 <= other[size] <= row[size] * 2]
        peers.sort(key=lambda other: ezr.dist(
            (ezr.xdist(table, row, other), log2(other[size] / row[size])), 2))
        peers = peers[:5]
        if len(peers) >= 3:
            typical = median(other[effort] for other in peers)
            comparisons.append((row[effort] / typical, row, typical, len(peers)))

    print("\nWhich projects used far more or far less effort than similar projects?")
    print("For each project, we use the median staff-months of up to five other projects.")
    print("Peers must be within half to twice its code size. We favor closer sizes and")
    print("similar ratings for factors like complexity, reliability, and team capability.")
    print(f"{len(comparisons)} of {len(rows)} projects with usable size and effort had "
          "at least three peers.")
    if flagged:
        print("* marks a record flagged above. Comparisons use the recorded figures.")
    for label, matches in (
        ("At least twice peer effort", sorted(
            (item for item in comparisons if item[0] >= 2), key=lambda item: -item[0])),
        ("At most half peer effort", sorted(
            (item for item in comparisons if item[0] <= 0.5), key=lambda item: item[0])),
    ):
        print(f"\n{label} ({len(matches)} projects)")
        if matches:
            print(" Project   Staff-months   Peer median   Difference    Ratio   Peers")
        for ratio, row, typical, count in matches:
            marker = "*" if row[project] in flagged else " "
            print(f" {row[project]:>6}{marker} {row[effort]:>13,.1f} {typical:>13,.1f}"
                  f" {row[effort] - typical:>+12,.1f} {ratio:>7.2f}x {count:>6}")


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    project, size, effort, defects = map(names.index, ("idX", "Kloc+", "Effort-", "Defects-"))
    rows, flagged = review(list(source), project, size, effort, defects)
    # Only input ratings enter ezr's distance. Size is handled separately on a log scale.
    table = ezr.Tbl([names])
    compare(table, rows, flagged, project, size, effort)


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
