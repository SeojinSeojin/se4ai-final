"""Screen NASA93 records and compare effort with similar projects."""

from math import hypot, isfinite, log2
from pathlib import Path
from statistics import median, quantiles

import ezr

DATA = Path(__file__).with_name("data") / "nasa93dem.csv"
PEERS = 5
EFFORT_FACTOR = 3


def valid_number(value, minimum, *, strict=False):
    if type(value) not in (float, int) or not isfinite(value):
        return False
    return value > minimum if strict else value >= minimum


def screen(rows, project, size, effort, defects):
    """Print review candidates and return IDs with unusable size or effort."""
    print("\n1. Records to check against source logs")
    print("The rate screen flags values more than three interquartile ranges")
    print("outside the middle half of the dataset on a log scale.")
    unusable = set()
    findings = {}
    for row in rows:
        for at, label, strict in (
            (size, "size", True), (effort, "effort", True),
            (defects, "defect count", False),
        ):
            if not valid_number(row[at], 0, strict=strict):
                reason = "missing" if row[at] == "?" else f"invalid ({row[at]})"
                findings.setdefault(row[project], []).append(f"{label} is {reason}")
                if at in (size, effort):
                    unusable.add(row[project])

    for at, units, strict in (
        (effort, "staff-months", True), (defects, "defects", False),
    ):
        rates = [
            (row, row[at] / row[size]) for row in rows
            if valid_number(row[size], 0, strict=True)
            and valid_number(row[at], 0, strict=strict)
        ]
        if len(rates) < 4:
            print(f"  Too few complete records to screen {units} per thousand lines.")
            continue
        q1, _, q3 = quantiles([log2(1 + rate) for _, rate in rates],
                              method="inclusive")
        margin = 3 * (q3 - q1)
        for row, rate in rates:
            if not q1 - margin <= log2(1 + rate) <= q3 + margin:
                findings.setdefault(row[project], []).append(
                    f"{row[at]:,.1f} {units} for {row[size]:,.1f} thousand lines "
                    f"({rate:,.1f} {units} per thousand lines)"
                )

    if findings:
        for project_id, reasons in sorted(findings.items()):
            print(f"  Project {project_id} — " + " | ".join(reasons))
        print("  These values warrant a source-log check. Unusual rates can be real.")
    else:
        print("  No records met the review criteria.")
    return unusable


def compare_effort(table, rows, project, size, effort):
    print("\n2. Projects that used much more or much less effort than peers")
    print(f"Peers are the {PEERS} closest other projects by size and recorded")
    print("cost-driver ratings. Size is compared on a log scale and weighted")
    print("equally with the ratings as a group. Expected effort is the peer")
    print("median staff-months per thousand lines multiplied by project size.")
    print(f"Flags require at least {EFFORT_FACTOR} times or at most "
          f"1/{EFFORT_FACTOR} of expected effort.")

    if len(rows) <= PEERS:
        print("  Too few projects with usable size and effort to compare.")
        return

    sizes = {row[project]: log2(row[size]) for row in rows}
    size_col = ezr.adds(sizes.values())
    scaled_sizes = {key: ezr.norm(size_col, value) for key, value in sizes.items()}

    results = []
    for row in rows:
        project_id = row[project]
        peers = sorted(
            (other for other in rows if other[project] != project_id),
            key=lambda other: (
                hypot(scaled_sizes[project_id] - scaled_sizes[other[project]],
                      ezr.xdist(table, row, other)),
                other[project],
            ),
        )[:PEERS]
        expected = row[size] * median(other[effort] / other[size] for other in peers)
        results.append((row[effort] / expected, project_id, row[effort],
                        expected, [other[project] for other in peers]))

    for title, matches in (
        ("Much more effort", sorted(
            (result for result in results if result[0] >= EFFORT_FACTOR),
            key=lambda result: -result[0],
        )),
        ("Much less effort", sorted(
            result for result in results if result[0] <= 1 / EFFORT_FACTOR
        )),
    ):
        print(f"\n  {title}")
        if not matches:
            print("    No projects met the threshold.")
        for ratio, project_id, actual, expected, peers in matches:
            peer_ids = ", ".join(map(str, peers))
            print(f"    Project {project_id} — {actual:,.1f} actual vs "
                  f"{expected:,.1f} expected staff-months "
                  f"({ratio:.2f}x expected, peers {peer_ids})")


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    rows = list(source)
    project, size, effort, defects = (
        names.index(name) for name in ("idX", "Kloc+", "Effort-", "Defects-")
    )

    print(f"NASA93 effort review — {len(rows)} projects")
    unusable = screen(rows, project, size, effort, defects)
    # Only cost drivers enter ezr's table statistics. Size is handled separately.
    driver_names = [name if name[-1] not in "+-" else name + "X" for name in names]
    table = ezr.Tbl([driver_names, *rows])
    eligible = [row for row in rows if row[project] not in unusable]
    compare_effort(table, eligible, project, size, effort)


if __name__ == "__main__":
    main()
