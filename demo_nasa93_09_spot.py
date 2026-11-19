"""Screen NASA project records and compare effort with similar projects."""

from math import log2
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE_PEERS = 11
PROJECT_PEERS = 7
AUDIT_FACTOR = 8
EFFORT_FACTOR = 2


def show(row, project_id, size, effort, expected, benchmark="peer median"):
    ratio = row[effort] / expected
    print(
        f"  Project {row[project_id]} ({row[size]:g} KLOC) used "
        f"{row[effort]:,.1f} staff-months versus a {benchmark} of "
        f"{expected:,.1f} ({ratio:.2f}×)."
    )


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    project_id = table.names.index("idX")
    size = table.names.index("Kloc+")
    effort = table.names.index("Effort-")
    comparable = [
        row for row in table.rows
        if row[size] != "?" and row[effort] != "?"
        and row[size] > 0 and row[effort] > 0
    ]
    size_logs = {id(row): log2(row[size]) for row in comparable}
    audits, comparisons = [], []

    for row in comparable:
        others = [peer for peer in comparable if peer is not row]

        def size_gap(peer):
            return abs(size_logs[id(row)] - size_logs[id(peer)])

        size_peers = sorted(others, key=size_gap)[:SIZE_PEERS]
        typical_rate = median(peer[effort] / peer[size] for peer in size_peers)
        expected = row[size] * typical_rate
        if row[effort] >= AUDIT_FACTOR * expected or row[effort] <= expected / AUDIT_FACTOR:
            audits.append((row, expected))

        # A doubling of size adds as much distance as a full rating mismatch.
        peers = sorted(
            others, key=lambda peer: size_gap(peer) + ezr.xdist(table, row, peer)
        )[:PROJECT_PEERS]
        expected = median(peer[effort] for peer in peers)
        comparisons.append((row, expected))

    print(f"NASA software effort review — {len(comparable)} of {len(table.rows)} projects compared")
    print("\n1. Records to check for a possible data-entry error")
    print(
        f"   Flagged when effort per KLOC is at least {AUDIT_FACTOR}× or at most "
        f"1/{AUDIT_FACTOR} of the median for the {SIZE_PEERS} closest projects by size."
    )
    print("   The median rate is scaled to each project's size. Check the recorded size and effort against the source.")
    for row in table.rows:
        for column, label in ((size, "size"), (effort, "effort")):
            if row[column] != "?" and row[column] <= 0:
                print(f"  Project {row[project_id]} has nonpositive {label} ({row[column]:g}).")
    if audits:
        for row, expected in sorted(audits, key=lambda pair: -abs(log2(pair[0][effort] / pair[1]))):
            show(row, project_id, size, effort, expected, "size-adjusted peer benchmark")
    else:
        print("  No extreme effort-per-size records met this threshold.")

    print("\n2. Projects that used much more or much less effort than similar projects")
    print(
        f"   Each project is compared with the median effort of its {PROJECT_PEERS} "
        "closest peers by code size and project ratings."
    )
    print("   Size is measured in thousands of lines of code (KLOC). Each project is left out of its own peer group.")
    ranked = sorted(comparisons, key=lambda pair: pair[0][effort] / pair[1])
    for heading, matches in (
        (f"At least {EFFORT_FACTOR}× as much effort", [
            pair for pair in reversed(ranked) if pair[0][effort] >= EFFORT_FACTOR * pair[1]
        ]),
        (f"At most 1/{EFFORT_FACTOR} as much effort", [
            pair for pair in ranked if pair[0][effort] <= pair[1] / EFFORT_FACTOR
        ]),
    ):
        print(f"\n   {heading} ({len(matches)} projects)")
        for row, expected in matches:
            show(row, project_id, size, effort, expected)
        if not matches:
            print("  No projects met this threshold.")


if __name__ == "__main__":
    main()
