"""Screen historical NASA software records and compare effort with peers."""

from math import hypot, isfinite, log2
from pathlib import Path
from statistics import median

import ezr


MIN_PEERS = 5
TARGET_PEERS = 7
REVIEW_LIMIT = 3.5
EFFORT_FACTOR = 2


def positive_number(value):
    return isinstance(value, (int, float)) and isfinite(value) and value > 0


def peer_baseline(table, project, candidates, size, effort):
    """Estimate effort from the median effort per KLOC of nearby projects."""
    neighbors = []
    for other in candidates:
        if other is project:
            continue
        size_gap = abs(log2(other[size]) - log2(project[size]))
        if size_gap <= 1:
            rating_gap = ezr.xdist(table, project, other)
            neighbors.append((hypot(size_gap, 2 * rating_gap), other))

    if len(neighbors) < MIN_PEERS:
        return None

    neighbors.sort(key=lambda pair: pair[0])
    cutoff = neighbors[min(TARGET_PEERS, len(neighbors)) - 1][0]
    rates = [other[effort] / other[size]
             for distance, other in neighbors if distance <= cutoff]
    return project[size] * median(rates), len(rates)


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    identifier, size, effort = (table.names.index(name)
                                for name in ("idX", "Kloc+", "Effort-"))

    print(f"NASA software effort review ({len(table.rows)} projects)")
    print("\n1. Records to verify against the source")
    valid = []
    for row in table.rows:
        if positive_number(row[size]) and positive_number(row[effort]):
            valid.append(row)
        else:
            print(f"  Project {row[identifier]} has missing or invalid size "
                  f"or effort (size {row[size]}, effort {row[effort]}).")

    if not valid:
        print("\n2. Effort versus similar projects")
        print("  No projects have usable size and effort.")
        return

    log_rates = [log2(row[effort] / row[size]) for row in valid]
    center = median(log_rates)
    spread = 1.4826 * median(abs(rate - center) for rate in log_rates)
    flagged = set()

    print(f"  The typical rate was {2 ** center:,.1f} staff-months per "
          "thousand lines of code (KLOC).")
    if spread:
        lower = center - REVIEW_LIMIT * spread
        upper = center + REVIEW_LIMIT * spread
        print(f"  Verify rates below {2 ** lower:,.2f} or above {2 ** upper:,.2f} "
              "staff-months per KLOC. These cutoffs reflect how much rates "
              "typically vary across the dataset.")
        for row, rate in zip(valid, log_rates):
            if rate < lower or rate > upper:
                flagged.add(row[identifier])
                print(f"  Project {row[identifier]} logged {row[effort]:,.1f} "
                      f"staff-months for {row[size]:g} KLOC "
                      f"({2 ** rate:,.1f} staff-months per KLOC).")
        if not flagged:
            print("  No records crossed the rate cutoff.")
        else:
            print("  Check the size, effort and units in the source records. "
                  "Genuine differences in project demands can also produce unusual rates.")
    else:
        print("  The rates had too little spread to apply the rate cutoff.")

    print("\n2. Projects that used much more or less effort than similar projects")
    print("  Peers are within a factor of two in size. The comparison uses up to "
          "seven closest projects by size and project ratings, including ties, "
          "and requires at least five.")
    print("  The benchmark scales the peers' median effort per KLOC to each "
          "project's size. Records flagged above are excluded as peers "
          "and can still be compared.")
    print("  Listed projects used at least twice or at most half the benchmark effort.")

    candidates = [row for row in valid if row[identifier] not in flagged]
    comparisons = []
    insufficient = []
    for row in valid:
        baseline = peer_baseline(table, row, candidates, size, effort)
        if baseline is None:
            insufficient.append(str(row[identifier]))
            continue
        expected, count = baseline
        ratio = row[effort] / expected
        if ratio >= EFFORT_FACTOR or ratio <= 1 / EFFORT_FACTOR:
            comparisons.append((ratio, row, expected, count))

    for heading, results in (
        ("Used more effort", sorted((item for item in comparisons if item[0] > 1),
                                    key=lambda item: -item[0])),
        ("Used less effort", sorted((item for item in comparisons if item[0] < 1),
                                    key=lambda item: item[0])),
    ):
        print(f"\n  {heading}")
        if not results:
            print("    No projects met the cutoff.")
        for ratio, row, expected, count in results:
            project_id = row[identifier]
            review = " (verify source)" if project_id in flagged else ""
            print(f"    Project {project_id}{review} used {row[effort]:,.1f} "
                  f"staff-months versus {expected:,.1f} for comparable work "
                  f"({ratio:.2f}x the benchmark, {count} peers).")

    if insufficient:
        print(f"\n  Too few comparable projects for IDs {', '.join(insufficient)}.")


if __name__ == "__main__":
    main()
