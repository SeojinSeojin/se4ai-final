"""Screen NASA93 effort records and compare projects with similar peers."""

from math import isfinite, log, log2
from pathlib import Path
from statistics import median

import ezr


def positive_number(value):
    return isinstance(value, (int, float)) and isfinite(value) and value > 0


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    project, size, effort = (
        table.names.index(name) for name in ("idX", "Kloc+", "Effort-")
    )
    usable = [
        row for row in table.rows
        if positive_number(row[size]) and positive_number(row[effort])
    ]
    print(f"NASA93 effort review | {len(table.rows)} projects")
    print("\n1. Records to verify against the original project logs")
    unusable = [
        str(row[project]) for row in table.rows
        if not (positive_number(row[size]) and positive_number(row[effort]))
    ]
    if unusable:
        print(f"  Missing or invalid size or effort: {', '.join(unusable)}.")
    if not usable:
        print("  No records have usable size and effort.")
        print("\n2. Effort versus similar projects\n  No comparisons available.")
        return

    rates = {row[project]: row[effort] / row[size] for row in usable}
    log_rates = {key: log(rate) for key, rate in rates.items()}
    middle = median(log_rates.values())
    mad = median(abs(rate - middle) for rate in log_rates.values())
    flagged = {
        key: abs(rate - middle) / (1.4826 * mad)
        for key, rate in log_rates.items()
        if mad and abs(rate - middle) > 3.5 * 1.4826 * mad
    }
    print(f"  Typical effort: {median(rates.values()):.1f} staff-months per 1,000 lines.")
    print("  The screen flags extreme rates on a log scale using the median")
    print("  and median absolute deviation. Check units and transcription first.")
    for row in sorted(usable, key=lambda row: -flagged.get(row[project], 0)):
        key = row[project]
        if key in flagged:
            print(f"  Project {key}: {row[size]:g} thousand lines, "
                  f"{row[effort]:g} staff-months ({rates[key]:.1f} per 1,000 lines).")
    if not flagged:
        print("  No extreme rates flagged." if mad else
              "  The rate screen needs variation around the median to set a cutoff.")

    print("\n2. Projects using far more or far less effort than similar projects")
    print("  I use up to five other projects within a factor of two in size,")
    print("  ranked by size difference and the recorded cost-driver ratings.")
    print("  Expected effort is the peers' median effort per 1,000 lines scaled")
    print("  to the project's size. Reports require at least three peers.")
    print("  Cutoffs are twice expected effort or half expected effort.")
    print("  Records flagged above are excluded as peers and marked * below.")

    comparisons = []
    sparse = []
    reference = [row for row in usable if row[project] not in flagged]
    for row in usable:
        peers = []
        for other in reference:
            if other is row:
                continue
            size_gap = abs(log2(other[size] / row[size]))
            if size_gap <= 1:
                distance = size_gap + ezr.xdist(table, row, other)
                peers.append((distance, other[project]))
        nearest = sorted(peers)[:5]
        if len(nearest) < 3:
            sparse.append(str(row[project]))
            continue
        expected = row[size] * median(rates[key] for _, key in nearest)
        comparisons.append((row[effort] / expected, row, expected, nearest))

    for label, results in (
        ("Far more effort", sorted(
            (item for item in comparisons if item[0] >= 2),
            key=lambda item: -item[0],
        )),
        ("Far less effort", sorted(
            (item for item in comparisons if item[0] <= 0.5),
            key=lambda item: item[0],
        )),
    ):
        print(f"\n  {label}")
        if not results:
            print("    No projects met the cutoff.")
        for ratio, row, expected, nearest in results:
            key = row[project]
            mark = "*" if key in flagged else ""
            peer_ids = ", ".join(str(peer) for _, peer in nearest)
            print(f"    Project {key}{mark}: {row[effort]:g} vs {expected:.1f} "
                  f"staff-months expected ({ratio:.2f}x, peers {peer_ids}).")
    if sparse:
        print(f"\n  Too few peers to compare projects {', '.join(sparse)}.")
    print("  A large gap warrants review. Project conditions can explain some gaps.")


if __name__ == "__main__":
    main()
