"""Screen NASA93 records and compare effort with similar projects."""

from collections import Counter
from math import hypot, isfinite, log, log2
from pathlib import Path
from statistics import median

import ezr


PEER_LIMIT = 5
MIN_PEERS = 3
EFFORT_FACTOR = 3
AUDIT_CUTOFF = 3.5


def positive(value):
    return isinstance(value, (int, float)) and isfinite(value) and value > 0


def audit_rates(records, size_at, value_at, label):
    """Flag extreme rates on a log scale using a median and robust spread."""
    rates = [
        (line, row, log(row[value_at] / row[size_at]))
        for line, row in records
        if positive(row[size_at]) and positive(row[value_at])
    ]
    if not rates:
        return []
    middle = median(rate for _, _, rate in rates)
    spread = 1.4826 * median(abs(rate - middle) for _, _, rate in rates)
    if not spread:
        return []
    return [
        (line, row, f"{row[value_at] / row[size_at]:,.2f} {label} per KLOC "
         f"({(rate - middle) / spread:+.1f} robust deviations from typical)")
        for line, row, rate in rates
        if abs(rate - middle) / spread >= AUDIT_CUTOFF
    ]


def compare_effort(table, records, size_at, effort_at):
    """Estimate effort from other projects with similar size and ratings."""
    eligible = [
        (line, row) for line, row in records
        if positive(row[size_at]) and positive(row[effort_at])
    ]
    comparisons = []
    for line, row in eligible:
        size = row[size_at]
        candidates = []
        for other_line, other in eligible:
            if other_line == line:
                continue
            size_gap = abs(log2(other[size_at] / size))
            if size_gap <= 1:
                distance = hypot(size_gap, ezr.xdist(table, row, other))
                candidates.append((distance, other_line, other))
        peers = sorted(candidates)[:PEER_LIMIT]
        if len(peers) >= MIN_PEERS:
            expected = median(other[effort_at] * size / other[size_at]
                              for _, _, other in peers)
            comparisons.append((row[effort_at] / expected, line, row,
                                expected, len(peers)))
    return comparisons


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    id_at, size_at, effort_at, defect_at = (
        table.names.index(name) for name in ("idX", "Kloc+", "Effort-", "Defects-")
    )
    records = list(enumerate(table.rows, start=2))
    id_counts = Counter(row[id_at] for _, row in records)

    def project(line, row):
        size = row[size_at]
        size_label = "size missing" if size == "?" else f"{size:g} KLOC"
        return f"Project {row[id_at]} (CSV line {line}, {size_label})"

    print(f"NASA93 review of {len(records)} projects. KLOC means thousand lines of code.")
    print("\n1. Possible data-entry errors to verify")
    print("Check duplicate project IDs, invalid values, and unusually high or low")
    print(f"effort or defects per KLOC (cutoff {AUDIT_CUTOFF:g} robust deviations")
    print("from the typical log rate). Extreme rates can also reflect real projects.")
    flags = []
    for line, row in records:
        if row[id_at] != "?" and id_counts[row[id_at]] > 1:
            flags.append((line, row, "project ID appears on more than one record"))
        for at, label in ((size_at, "size"), (effort_at, "effort"), (defect_at, "defects")):
            value = row[at]
            if value == "?":
                continue
            valid = positive(value) or (at == defect_at and value == 0)
            if not valid:
                flags.append((line, row, f"invalid {label} ({value})"))
    flags.extend(audit_rates(records, size_at, effort_at, "staff-months"))
    flags.extend(audit_rates(records, size_at, defect_at, "defects"))
    if not flags:
        print("  No records met these checks.")
    for line, row, reason in sorted(flags, key=lambda flag: flag[0]):
        print(f"  {project(line, row)}: {reason}.")

    comparisons = compare_effort(table, records, size_at, effort_at)
    print("\n2. Projects that used far more or far less effort than their peers")
    print("Peers are other projects between half and twice the size, ranked by size")
    print("and project ratings. The benchmark is the median effort of the closest")
    print("five available peers after scaling each peer's effort to the project's size.")
    print(f"A comparison needs at least {MIN_PEERS} peers and valid size and effort "
          f"({len(comparisons)} of {len(records)} projects compared).")
    print("The table below shows recorded effort at least three times the benchmark")
    print("or at most one-third of it. Effort is in staff-months.")

    high = sorted((item for item in comparisons if item[0] >= EFFORT_FACTOR),
                  key=lambda item: -item[0])
    low = sorted((item for item in comparisons if item[0] <= 1 / EFFORT_FACTOR),
                 key=lambda item: item[0])
    for heading, group in (("Far more effort", high), ("Far less effort", low)):
        print(f"\n{heading}")
        if not group:
            print("  No projects met the threshold.")
        for ratio, line, row, expected, count in group:
            print(f"  {project(line, row)}: {row[effort_at]:,.1f} recorded vs "
                  f"{expected:,.1f} typical ({ratio:.2f}×, {count} peers).")


if __name__ == "__main__":
    main()
