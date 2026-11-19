"""Screen NASA93 records and compare effort against similar projects."""

from math import hypot, isfinite, log2
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE_PEERS = 10
PROFILE_PEERS = 7
REVIEW_FACTOR = 5
EFFORT_FACTOR = 2


def usable(value, allow_zero=False):
    return value != "?" and isfinite(value) and (value > 0 or (allow_zero and value == 0))


def size_gap(row, peer, size):
    return abs(log2(row[size]) - log2(peer[size]))


def estimate(row, peers, size, outcome):
    """Scale each peer's outcome to this project's size, then take the median."""
    return median(peer[outcome] * (row[size] / peer[size]) for peer in peers)


def report():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    project, size, effort, defects = (
        table.names.index(name) for name in ("idX", "Kloc+", "Effort-", "Defects-")
    )
    checks = (
        (size, "size in thousands of lines", False),
        (effort, "effort in staff-months", False),
        (defects, "defect count", True),
    )
    sized = [row for row in table.rows if usable(row[size])]
    effort_rows = [row for row in sized if usable(row[effort])]
    references = {
        outcome: [row for row in sized if usable(row[outcome], allow_zero)]
        for outcome, _, allow_zero in checks[1:]
    }

    print(f"NASA93 project review ({len(table.rows)} records)")
    print("\n1. Records to check for possible entry errors")
    print(f"Review missing or invalid values and {REVIEW_FACTOR}× discrepancies "
          f"from the size-adjusted median of the {SIZE_PEERS} closest projects by size.")
    print("Check the source records before correcting anything. Unusual values can be real.")
    flags = 0
    for row in table.rows:
        for outcome, label, allow_zero in checks:
            if not usable(row[outcome], allow_zero):
                print(f"  Project {row[project]} has missing or invalid {label} "
                      f"({row[outcome]}).")
                flags += 1
                continue
            if outcome == size or not usable(row[size]):
                continue
            peers = sorted(
                (peer for peer in references[outcome] if peer is not row),
                key=lambda peer: size_gap(row, peer, size),
            )[:SIZE_PEERS]
            if len(peers) < SIZE_PEERS:
                continue
            expected = estimate(row, peers, size, outcome)
            actual = row[outcome]
            too_high = actual > 0 and actual >= REVIEW_FACTOR * expected
            too_low = expected > 0 and actual <= expected / REVIEW_FACTOR
            if too_high or too_low:
                print(f"  Project {row[project]} ({row[size]:g} thousand lines) "
                      f"records {actual:,.1f} for {label}, versus {expected:,.1f} "
                      "from the size comparison.")
                flags += 1
    if not flags:
        print("  No values met the review criteria.")

    print("\n2. Projects that used much more or much less effort than similar projects")
    print(f"Match each project to its {PROFILE_PEERS} closest other projects by size "
          "and project ratings. One doubling in size counts the same as a mismatch "
          "on one quarter of the ratings.")
    print(f"Show projects at or above {EFFORT_FACTOR}× peer effort or at or below "
          f"1/{EFFORT_FACTOR} of peer effort. Peer figures are adjusted to the project's size.")
    print(f"Compared {len(effort_rows) if len(effort_rows) > PROFILE_PEERS else 0} projects. "
          "Projects with valid size and effort remain eligible even if flagged above.")
    more, less = [], []
    for row in effort_rows:
        peers = sorted(
            (peer for peer in effort_rows if peer is not row),
            key=lambda peer: hypot(size_gap(row, peer, size),
                                   2 * ezr.xdist(table, row, peer)),
        )[:PROFILE_PEERS]
        if len(peers) < PROFILE_PEERS:
            continue
        expected = estimate(row, peers, size, effort)
        ratio = row[effort] / expected
        if ratio >= EFFORT_FACTOR:
            more.append((ratio, row, expected, peers))
        elif ratio <= 1 / EFFORT_FACTOR:
            less.append((ratio, row, expected, peers))
    for label, results, reverse in (("Much more", more, True), ("Much less", less, False)):
        print(f"\n  {label} effort ({len(results)} projects)")
        for ratio, row, expected, peers in sorted(
            results, key=lambda result: result[0], reverse=reverse
        ):
            peer_ids = ", ".join(str(peer[project]) for peer in peers)
            print(f"    Project {row[project]} ({row[size]:g} thousand lines) used "
                  f"{row[effort]:,.1f} staff-months versus {expected:,.1f} for its peers "
                  f"({ratio:.2f}× peer effort). Peers {peer_ids}.")


if __name__ == "__main__":
    report()
