"""Screen NASA93 effort records and compare projects with similar work."""

import csv
import math
from itertools import combinations
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
EFFORT = "Effort-"
PEER_COUNT = 7
LARGE_DIFFERENCE = 3


def read_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        ratings = [name for name in reader.fieldnames
                   if not name[0].isupper() and name[-1] not in "+-X"]
        projects = []
        for record in reader:
            project = {}
            for name, raw in record.items():
                value = raw.strip()
                if value in ("", "?"):
                    project[name] = None
                elif name[0].isupper():
                    project[name] = float(value)
                else:
                    project[name] = value
            projects.append(project)
    return projects, ratings


def positive(value):
    return value is not None and math.isfinite(value) and value > 0


def effort_screen(projects):
    """Fit a robust size-effort trend and return its most extreme departures."""
    points = [(math.log(p[SIZE]), math.log(p[EFFORT])) for p in projects]
    slopes = [(y2 - y1) / (x2 - x1)
              for (x1, y1), (x2, y2) in combinations(points, 2) if x1 != x2]
    slope = median(slopes) if slopes else 0
    intercept = median(y - slope * x for x, y in points)
    residuals = [y - (intercept + slope * x) for x, y in points]
    spread = median(abs(error) for error in residuals)
    # Require both a large proportional departure and a robust outlier score.
    cutoff = max(math.log(LARGE_DIFFERENCE), 3.5 * 1.4826 * spread)
    return sorted(
        ((project, math.exp(residual), math.exp(intercept + slope * x))
         for project, (x, _), residual in zip(projects, points, residuals)
         if abs(residual) >= cutoff),
        key=lambda result: abs(math.log(result[1])), reverse=True,
    )


def peer_distance(project, other, ratings):
    size_gap = abs(math.log2(project[SIZE]) - math.log2(other[SIZE]))
    shared = [(project[name], other[name]) for name in ratings
              if project[name] is not None and other[name] is not None]
    if not shared:
        return math.inf
    return size_gap + sum(left != right for left, right in shared) / len(shared)


def compare_peers(projects, ratings):
    comparisons = []
    for project in projects:
        candidates = [(peer_distance(project, other, ratings), other)
                      for other in projects if other is not project]
        candidates = sorted((item for item in candidates if math.isfinite(item[0])),
                            key=lambda item: (item[0], item[1]["idX"]))
        if len(candidates) < PEER_COUNT:
            continue
        peers = [other for _, other in candidates[:PEER_COUNT]]
        expected = median(other[EFFORT] for other in peers)
        comparisons.append((project, project[EFFORT] / expected, expected, peers))
    return sorted(comparisons, key=lambda result: result[1])


def project_summary(project):
    return (f"Project {project['idX']}: {project[SIZE]:,.1f} thousand lines, "
            f"{project[EFFORT]:,.1f} staff-months")


def main():
    projects, ratings = read_projects()
    eligible = [p for p in projects if positive(p[SIZE]) and positive(p[EFFORT])]
    print(f"NASA93 effort review | {len(projects)} projects")
    print("\n1. Records to check against the source")
    print("The size check flags unusually large departures from the dataset's typical")
    print("size–effort relationship. A flag can reflect a data-entry error or real work.")
    for project in projects:
        for name, label in ((SIZE, "code size"), (EFFORT, "effort")):
            value = project[name]
            if value is not None and not positive(value):
                print(f"Project {project['idX']}: check {label} ({value:g}).")
    missing = sum(p[SIZE] is None or p[EFFORT] is None for p in projects)
    if missing:
        print(f"{missing} projects lack size or effort and cannot be compared.")
    flags = effort_screen(eligible) if len(eligible) >= 3 else []
    for project, ratio, expected in flags:
        print(f"  {project_summary(project)} | {ratio:.2f} times the size benchmark "
              f"({expected:,.1f} staff-months)")
    if not flags:
        print("  No extreme size–effort departures found." if len(eligible) >= 3
              else "  Too few complete records for the size check.")

    print("\n2. Projects that used far more or far less effort than similar projects")
    print(f"Each benchmark is the median effort of the {PEER_COUNT} closest other projects.")
    print("Peers are matched on code size and project ratings. Effort and defects")
    print("are excluded from matching. The report shows differences of at least threefold.")
    comparisons = compare_peers(eligible, ratings)
    print(f"Peer benchmarks available for {len(comparisons)} of {len(projects)} projects.")
    for label, results in (
        ("Far more effort", [r for r in reversed(comparisons) if r[1] >= LARGE_DIFFERENCE]),
        ("Far less effort", [r for r in comparisons if r[1] <= 1 / LARGE_DIFFERENCE]),
    ):
        print(f"\n{label}")
        if not results:
            print("  No projects met the threefold threshold.")
        for project, ratio, expected, peers in results:
            ids = ", ".join(peer["idX"] for peer in peers)
            print(f"  {project_summary(project)} | {ratio:.2f} times peer median "
                  f"({expected:,.1f} staff-months) | peer IDs {ids}")


if __name__ == "__main__":
    main()
