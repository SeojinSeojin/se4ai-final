"""Screen NASA93 records and compare reported effort with similar projects."""

from collections import Counter
from math import isfinite, log
from pathlib import Path
from statistics import median

import ezr


def usable(value, *, allow_zero=False):
    return (
        isinstance(value, (int, float))
        and isfinite(value)
        and (value >= 0 if allow_zero else value > 0)
    )


def record_checks(projects, columns, ids, label):
    findings = []
    for row in projects:
        reasons = []
        if row[ids] == "?":
            reasons.append("missing project ID")
        for index, name, allow_zero in columns:
            value = row[index]
            if not usable(value, allow_zero=allow_zero):
                detail = "missing" if value == "?" else f"invalid ({value})"
                reasons.append(f"{name} is {detail}")
        if reasons:
            findings.append(f"{label(row)} — {', '.join(reasons)}")

    size = columns[0][0]
    for index, name, _ in columns[1:]:
        rates = [
            (row, row[index] / row[size])
            for row in projects
            if usable(row[index]) and usable(row[size])
        ]
        if len(rates) < 3:
            continue
        logs = [log(rate) for _, rate in rates]
        center = median(logs)
        spread = 1.4826 * median(abs(value - center) for value in logs)
        if spread == 0:
            continue
        typical = median(rate for _, rate in rates)
        for (row, rate), value in zip(rates, logs):
            if abs(value - center) > 3.5 * spread:
                findings.append(
                    f"{label(row)} — {row[index]:,} {name} for "
                    f"{row[size]:g} KLOC ({rate:,.2f} per KLOC versus "
                    f"{typical:,.2f} typically)."
                )
    return findings


def compare_effort(table, size, effort):
    eligible = [
        row for row in table.rows if usable(row[size]) and usable(row[effort])
    ]
    comparisons = []
    too_few = 0
    for row in eligible:
        candidates = []
        for peer in eligible:
            if peer is row or not row[size] / 3 <= peer[size] <= row[size] * 3:
                continue
            # Combine rating differences with the relative difference in size.
            ratings = ezr.xdist(table, row, peer)
            size_gap = abs(log(peer[size] / row[size])) / log(3)
            candidates.append((ezr.dist((ratings, size_gap), 2), peer))
        peers = [peer for _, peer in sorted(candidates, key=lambda item: item[0])[:7]]
        if len(peers) < 3:
            too_few += 1
            continue
        expected = row[size] * median(peer[effort] / peer[size] for peer in peers)
        comparisons.append((row[effort] / expected, row, expected, len(peers)))
    return comparisons, too_few, len(table.rows) - len(eligible)


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    ids, size, effort, defects = (
        table.names.index(name) for name in ("idX", "Kloc+", "Effort-", "Defects-")
    )
    counts = Counter(row[ids] for row in table.rows)
    lines = {id(row): line for line, row in enumerate(table.rows, start=2)}

    def label(row):
        return f"Project {row[ids]} (CSV line {lines[id(row)]})"

    print(f"NASA93 effort review | {len(table.rows)} records | KLOC = thousands of lines of code")
    print("\n1. Records to verify against the source")
    print("The screen checks missing or invalid values, reused IDs, and extreme")
    print("effort or defect counts per KLOC. Verify flagged records before correcting them.")
    findings = [
        f"Project ID {project} is reused on CSV lines "
        + ", ".join(str(lines[id(row)]) for row in table.rows if row[ids] == project)
        + ". Check whether these are distinct projects."
        for project, count in counts.items()
        if project != "?" and count > 1
    ]
    findings.extend(record_checks(
        table.rows,
        ((size, "KLOC", False), (effort, "staff-months", False), (defects, "defects", True)),
        ids,
        label,
    ))
    for finding in findings or ["No records triggered the checks."]:
        print(f"  {finding}")

    print("\n2. Projects with unusually high or low effort")
    print("For each project, use up to seven other projects closest in size and")
    print("project ratings, all within a factor of three in size. Estimate effort")
    print("from the peers' median staff-months per KLOC, scaled to the project's size.")
    print("Reported values are used as filed, including records flagged for review.")
    comparisons, too_few, missing = compare_effort(table, size, effort)

    for title, rows in (
        ("Far more effort (at least 3× the peer estimate)",
         sorted((item for item in comparisons if item[0] >= 3), reverse=True,
                key=lambda item: item[0])),
        ("Far less effort (at most one-third of the peer estimate)",
         sorted((item for item in comparisons if item[0] <= 1 / 3),
                key=lambda item: item[0])),
    ):
        print(f"  {title}")
        if not rows:
            print("    None met this cutoff.")
        for ratio, row, expected, count in rows:
            print(
                f"    {label(row)} — {row[effort]:,.1f} actual vs "
                f"{expected:,.1f} estimated staff-months "
                f"({ratio:.2f}× the estimate, {count} peers)."
            )
    print(f"  Compared {len(comparisons)} records. Skipped {too_few} with fewer than")
    print(f"  three size-matched peers and {missing} with missing or invalid size or effort.")


if __name__ == "__main__":
    main()
