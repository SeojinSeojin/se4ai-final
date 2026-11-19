"""Screen NASA93 records and compare effort with similar projects."""

from math import isfinite, log, log2
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
PEER_LIMIT = 7
SIZE_FACTOR = 3
EFFORT_FACTOR = 2


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def review_records(rows, project, size, effort, defects):
    """Find invalid values and unusually high or low rates per KLOC."""
    for row in rows:
        for col, label, positive in (
            (size, "code size", True), (effort, "effort", True), (defects, "defects", False)
        ):
            value = row[col]
            if value == "?":
                print(f"  Project {row[project]}: {label} is missing.")
                yield row[project]
            elif not finite_number(value) or value < 0 or (positive and value == 0):
                print(f"  Project {row[project]}: invalid {label} ({value}).")
                yield row[project]

    for col, label in ((effort, "staff-months"), (defects, "defects")):
        rates = [
            (row, log(row[col] / row[size]))
            for row in rows
            if finite_number(row[size]) and row[size] > 0
            and finite_number(row[col]) and row[col] > 0
        ]
        if not rates:
            continue
        center = median(rate for _, rate in rates)
        spread = 1.4826 * median(abs(rate - center) for _, rate in rates)
        cutoff = max(3.5 * spread, log(3))
        for row, rate in sorted(rates, key=lambda item: abs(item[1] - center), reverse=True):
            if abs(rate - center) >= cutoff:
                print(
                    f"  Project {row[project]}: {row[col]:,.1f} {label} for "
                    f"{row[size]:g} KLOC ({row[col] / row[size]:.1f} per KLOC)."
                )
                yield row[project]


def compare_effort(table, rows, size, effort):
    """Estimate effort from the median size-adjusted effort of nearby projects."""
    for row in rows:
        candidates = [
            other for other in rows
            if other is not row and 1 / SIZE_FACTOR <= other[size] / row[size] <= SIZE_FACTOR
        ]

        def distance(other):
            size_gap = log2(other[size] / row[size]) / log2(SIZE_FACTOR)
            return ezr.dist((ezr.xdist(table, row, other), size_gap), 2)

        peers = sorted(candidates, key=distance)[:PEER_LIMIT]
        if len(peers) >= 3:
            expected = row[size] * median(peer[effort] / peer[size] for peer in peers)
            yield row[effort] / expected, row, expected, len(peers)


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    rows = list(source)
    project, size, effort, defects = map(names.index, ("idX", "Kloc+", "Effort-", "Defects-"))
    print(f"NASA93 effort review across {len(rows)} projects")
    print("\n1. Records to verify against the source")
    print("KLOC means thousands of lines of code. Extreme rates can reflect real projects.")
    print("Check the recorded values and units for these unusually high or low rates.")
    flagged = set(review_records(rows, project, size, effort, defects))
    if not flagged:
        print("  No records flagged.")

    eligible = [
        row for row in rows
        if finite_number(row[size]) and row[size] > 0
        and finite_number(row[effort]) and row[effort] > 0
    ]
    # Build the ezr table from project descriptors. Keep outcomes out of distance.
    indices = [col.at for col in ezr.Tbl([names]).x]
    # Keep the original positions so ezr can compare the original rows.
    descriptors = [name if i in indices else "SkipX" for i, name in enumerate(names)]
    table = ezr.Tbl([descriptors, *eligible])
    comparisons = sorted(compare_effort(table, eligible, size, effort), key=lambda item: item[0])
    print("\n2. Projects that used much more or much less effort than their peers")
    print(
        "Compared each project with up to seven others within a factor of three in code size. "
        "Peers were ranked by size and project ratings. Expected effort uses their median "
        "staff-months per KLOC, scaled to the project's size."
    )
    print(f"Compared {len(comparisons)} of {len(rows)} projects with at least three peers.")
    compared_ids = {row[project] for _, row, _, _ in comparisons}
    skipped = [str(row[project]) for row in rows if row[project] not in compared_ids]
    if skipped:
        print("No peer estimate for project IDs " + ", ".join(skipped) + ".")
    for label, matches in (
        ("At least twice the peer estimate", [x for x in reversed(comparisons) if x[0] >= EFFORT_FACTOR]),
        ("At most half the peer estimate", [x for x in comparisons if x[0] <= 1 / EFFORT_FACTOR]),
    ):
        print(f"\n{label}")
        if not matches:
            print("  None.")
        for ratio, row, expected, count in matches:
            review = " [verify record]" if row[project] in flagged else ""
            print(
                f"  Project {row[project]} ({row[size]:g} KLOC): {row[effort]:,.1f} vs "
                f"{expected:,.1f} staff-months ({ratio:.2f}x, {count} peers){review}"
            )


if __name__ == "__main__":
    main()
