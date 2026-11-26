"""Screen NASA93 records and compare staff effort with similar projects."""

import csv
import math
from collections import Counter
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
PEER_COUNT = 7
MIN_PEERS = 3
SIZE_WINDOW = math.log(3)
EFFORT_FACTOR = 2
OUTLIER_LIMIT = 3.5


def read_projects():
    projects = []
    issues = []
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        for row in reader:
            project = {name: value.strip() for name, value in row.items()}
            project_id = project["idX"]
            project["label"] = f"Project {project_id} (CSV line {reader.line_num})"
            for name in reader.fieldnames:
                value = project[name]
                if value == "?":
                    project[name] = None
                elif name[0].isupper() and not name.endswith("X"):
                    try:
                        number = float(value)
                        if not math.isfinite(number):
                            raise ValueError
                        if name in (SIZE, EFFORT) and number <= 0:
                            raise ValueError
                        if name == DEFECTS and (number < 0 or not number.is_integer()):
                            raise ValueError
                        project[name] = number
                    except ValueError:
                        issues.append(f"{project['label']}: invalid {name} value {value!r}.")
                        project[name] = None
            if project["idX"] is None:
                issues.append(f"{project['label']}: missing project ID.")
            projects.append(project)

    ids = Counter(p["idX"] for p in projects if p["idX"] is not None)
    for project in projects:
        if ids[project["idX"]] > 1:
            issues.append(f"{project['label']}: ID occurs {ids[project['idX']]} times. Verify the ID.")
    ratings = [
        name for name in reader.fieldnames
        if name[0].islower() and not name.endswith(("+", "-", "X"))
        and len({p[name] for p in projects if p[name] is not None}) > 1
    ]
    return projects, ratings, issues


def size_trend(projects, outcome, offset=0):
    """Fit a robust line on log scales using the median pairwise slope."""
    points = [
        (math.log(p[SIZE]), math.log(p[outcome] + offset), p)
        for p in projects if p[SIZE] is not None and p[outcome] is not None
    ]
    slopes = [
        (y2 - y1) / (x2 - x1)
        for i, (x1, y1, _) in enumerate(points)
        for x2, y2, _ in points[i + 1:] if x1 != x2
    ]
    if not slopes:
        return None, []
    slope = median(slopes)
    intercept = median(y - slope * x for x, y, _ in points)
    residuals = [(y - (intercept + slope * x), p) for x, y, p in points]
    scale = 1.4826 * median(abs(error) for error, _ in residuals)
    flags = []
    limit = max(OUTLIER_LIMIT * scale, math.log(3))
    for error, project in sorted(residuals, key=lambda item: -abs(item[0])):
        if abs(error) > limit:
            typical = math.exp(intercept + slope * math.log(project[SIZE])) - offset
            flags.append((project, max(0, typical)))
    return slope, flags


def peer_comparisons(projects, ratings, slope):
    eligible = [p for p in projects if p[SIZE] is not None and p[EFFORT] is not None]
    results = []
    for project in eligible:
        neighbors = []
        for peer in eligible:
            if peer is project:
                continue
            if project["idX"] is not None and peer["idX"] == project["idX"]:
                continue
            size_gap = abs(math.log(project[SIZE] / peer[SIZE]))
            if size_gap > SIZE_WINDOW:
                continue
            matched = [
                project[name] == peer[name] for name in ratings
                if project[name] is not None and peer[name] is not None
            ]
            if ratings and len(matched) * 2 < len(ratings):
                continue
            rating_gap = 1 - sum(matched) / len(matched) if matched else 0
            distance = size_gap / SIZE_WINDOW + rating_gap
            neighbors.append((distance, size_gap, peer))
        neighbors.sort(key=lambda item: item[:2])
        peers = [peer for _, _, peer in neighbors[:PEER_COUNT]]
        if len(peers) < MIN_PEERS:
            continue
        typical = median(p[EFFORT] * (project[SIZE] / p[SIZE]) ** slope for p in peers)
        results.append((project[EFFORT] / typical, project, typical, len(peers)))
    return results


def main():
    projects, ratings, issues = read_projects()
    print(f"NASA93 project review ({len(projects)} records)")
    print("\n1. Records to check for possible data entry errors")
    slope, effort_flags = size_trend(projects, EFFORT)
    _, defect_flags = size_trend(projects, DEFECTS, offset=1)
    for outcome, unit, flags in (
        (EFFORT, "staff-months", effort_flags),
        (DEFECTS, "defects", defect_flags),
    ):
        for project, typical in flags:
            issues.append(
                f"{project['label']}: {project[outcome]:,.1f} {unit} at "
                f"{project[SIZE]:g} thousand lines of code. The size trend gives "
                f"about {typical:,.1f} {unit}."
            )
    for issue in issues:
        print(f"  - {issue}")
    if not issues:
        print("  No records met the screening rules.")
    print("  The size screen flags unusually large deviations from the historical trend.")
    print("  Check these records against the source. Unusual values can reflect real projects.")

    print("\n2. Projects that used much more or much less effort than similar projects")
    if slope is None:
        print("  There are too few distinct project sizes with reported effort to compare.")
        return
    results = peer_comparisons(projects, ratings, slope)
    print(
        "  Each comparison uses the median effort of up to seven other projects "
        "chosen by size and matching project ratings."
    )
    print(
        "  Peers are within a factor of three in code size, and their effort is "
        "adjusted to the project's size before taking the median."
    )
    print(f"  Compared {len(results)} of {len(projects)} records with at least three peers.")
    for title, rows in (
        ("At least twice peer effort", sorted(
            (row for row in results if row[0] >= EFFORT_FACTOR),
            key=lambda row: -row[0],
        )),
        ("At most half peer effort", sorted(
            (row for row in results if row[0] <= 1 / EFFORT_FACTOR),
            key=lambda row: row[0],
        )),
    ):
        print(f"\n  {title}")
        if not rows:
            print("    No projects met this threshold.")
        for ratio, project, typical, count in rows:
            print(
                f"    {project['label']}: {project[EFFORT]:,.1f} staff-months "
                f"vs. {typical:,.1f} typical ({ratio:.2f}×, {count} peers)."
            )


if __name__ == "__main__":
    main()
