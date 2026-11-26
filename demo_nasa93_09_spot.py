"""Spot questionable records and unusual effort in the NASA93 data."""

import csv
import math
from collections import Counter
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
EFFORT = "Effort-"
DEFECTS = "Defects-"
PEER_COUNT = 5
PEER_FACTOR = 2


def read_projects():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        columns = [name.strip() for name in next(reader)]
        projects = []
        issues = []
        for number, cells in enumerate(reader, start=2):
            if len(cells) != len(columns):
                issues.append(f"CSV line {number} has {len(cells)} fields; expected {len(columns)}.")
                continue
            project = {}
            for name, cell in zip(columns, cells):
                value = cell.strip()
                if value == "?" or not value:
                    value = None
                elif name[0].isupper():
                    try:
                        value = float(value)
                        if not math.isfinite(value):
                            raise ValueError
                    except ValueError:
                        issues.append(f"CSV line {number}, {name}: invalid number {cell.strip()!r}.")
                        value = None
                if value is not None and (
                    (name in (SIZE, EFFORT) and value <= 0)
                    or (name == DEFECTS and value < 0)
                ):
                    issues.append(f"CSV line {number}, {name}: invalid value {value:g}.")
                    value = None
                project[name] = value
            projects.append((number, project))
    return columns, projects, issues


def label(record):
    line, project = record
    identifier = project["idX"]
    return f"Project {identifier or '(ID missing)'} (CSV line {line})"


def rate_flags(records, outcome):
    rates = [
        (record, math.log(project[outcome] / project[SIZE]))
        for record in records
        for _, project in [record]
        if project[SIZE] is not None and project[outcome] is not None and project[outcome] > 0
    ]
    if len(rates) < 5:
        return []
    center = median(rate for _, rate in rates)
    mad = median(abs(rate - center) for _, rate in rates)
    cutoff = max(math.log(3), 3.5 * 1.4826 * mad)
    return sorted(
        [(record, math.exp(rate - center)) for record, rate in rates if abs(rate - center) > cutoff],
        key=lambda pair: abs(math.log(pair[1])),
        reverse=True,
    )


def peer_distance(project, other, ratings):
    # Size gets half the weight. A twofold size gap incurs the full size penalty.
    size_gap = min(1, abs(math.log2(project[SIZE] / other[SIZE])))
    comparable = [
        project[name] != other[name] for name in ratings
        if project[name] is not None and other[name] is not None
    ]
    rating_gap = sum(comparable) / len(comparable) if comparable else 1
    return (size_gap + rating_gap) / 2, abs(math.log2(project[SIZE] / other[SIZE]))


def effort_comparisons(records, ratings, suspect_lines):
    usable = [(line, p) for line, p in records if p[SIZE] is not None and p[EFFORT] is not None]
    comparisons = []
    for line, project in usable:
        candidates = [
            record for record in usable
            if record[0] != line and record[0] not in suspect_lines
            and 0.5 <= record[1][SIZE] / project[SIZE] <= 2
        ]
        candidates.sort(key=lambda record: peer_distance(project, record[1], ratings))
        peers = candidates[:PEER_COUNT]
        if len(peers) < PEER_COUNT:
            continue
        expected = median(peer[EFFORT] for _, peer in peers)
        comparisons.append((project[EFFORT] / expected, (line, project), expected, peers))
    return comparisons


def main():
    columns, records, issues = read_projects()
    ratings = [
        name for name in columns
        if not name[0].isupper() and not name.endswith(("+", "-", "X"))
        and len({p[name] for _, p in records if p[name] is not None}) > 1
    ]
    identifiers = Counter(p["idX"] for _, p in records if p["idX"] is not None)
    effort_flags = rate_flags(records, EFFORT)
    defect_flags = rate_flags(records, DEFECTS)
    suspect_lines = {line for (line, _), _ in effort_flags}

    print(f"NASA93 software project review ({len(records)} records)")
    print("\n1. Records to verify against the original reports")
    print("Extreme effort and defect rates are possible data-entry errors or genuine exceptions.")
    print("The screen uses the median and median absolute deviation of log rates,")
    print("with a minimum threefold gap from the typical rate.")
    for issue in issues:
        print(f"  {issue}")
    for identifier, count in identifiers.items():
        if count > 1:
            lines = ", ".join(str(line) for line, p in records if p["idX"] == identifier)
            print(f"  Duplicate project ID {identifier} on CSV lines {lines}.")
    for outcome, units, flags in (
        (EFFORT, "staff-months", effort_flags),
        (DEFECTS, "defects", defect_flags),
    ):
        if not flags:
            print(f"  No extreme {units} per thousand lines of code.")
        for record, factor in flags:
            _, project = record
            print(f"  {label(record)}: {project[outcome]:g} {units} for {project[SIZE]:g} "
                  f"thousand lines of code ({factor:.2g} times the typical rate).")

    print("\n2. Projects that used much more or much less effort than similar projects")
    print("The benchmark is the median staff-months of five other projects within half")
    print("to twice the code size, ranked by size and matching project ratings.")
    print("Records flagged for extreme effort rates are excluded from peer benchmarks.")
    comparisons = effort_comparisons(records, ratings, suspect_lines)
    print(f"Compared {len(comparisons)} of {len(records)} records with five eligible peers.")
    for heading, results in (
        ("At least twice the peer effort", [row for row in comparisons if row[0] >= PEER_FACTOR]),
        ("At most half the peer effort", [row for row in comparisons if row[0] <= 1 / PEER_FACTOR]),
    ):
        print(f"\n  {heading}")
        if not results:
            print("    None.")
        for ratio, record, expected, peers in sorted(
            results, key=lambda row: abs(math.log(row[0])), reverse=True
        ):
            line, project = record
            peer_ids = ", ".join(f"{p['idX']} (line {n})" for n, p in peers)
            review = " [verify reported effort]" if line in suspect_lines else ""
            print(f"    {label(record)}: {project[EFFORT]:g} staff-months vs. peer median "
                  f"{expected:g} ({ratio:.2f} times){review}. Peers: {peer_ids}.")


if __name__ == "__main__":
    main()
