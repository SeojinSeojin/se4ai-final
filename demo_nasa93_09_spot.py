"""Screen NASA software records and compare effort with similar projects."""

import csv
import math
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
EFFORT = "Effort-"


def read_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.reader(source)
        headers = [name.strip() for name in next(reader)]
        projects = []
        for line, row in enumerate(reader, start=2):
            values = {}
            for name, raw in zip(headers, row):
                value = raw.strip()
                if value in ("", "?"):
                    values[name] = None
                elif name[0].isupper() and not name.endswith("X"):
                    try:
                        values[name] = float(value)
                    except ValueError:
                        values[name] = math.nan
                else:
                    values[name] = value
            projects.append((line, values))
    ratings = [
        name for name in headers
        if name[0].islower() and not name.endswith(("X", "+", "-"))
    ]
    return projects, ratings


def label(project):
    line, values = project
    return f"Project {values['idX'] or '(missing ID)'} (CSV line {line})"


def usable(value):
    return value is not None and math.isfinite(value) and value > 0


def size_trend(projects):
    points = [
        (math.log(values[SIZE]), math.log(values[EFFORT]))
        for _, values in projects
    ]
    slope = median(
        (y2 - y1) / (x2 - x1)
        for (x1, y1), (x2, y2) in combinations(points, 2)
        if x1 != x2
    )
    offsets = [y - slope * x for x, y in points]
    intercept = median(offsets)
    spread = 1.4826 * median(abs(offset - intercept) for offset in offsets)
    return slope, intercept, max(math.log(6), 3.5 * spread)


def peer_estimate(project, projects, ratings, slope):
    line, values = project
    candidates = []
    for other_line, other in projects:
        if other_line == line or (
            values["idX"] is not None and values["idX"] == other["idX"]
        ):
            continue
        size_gap = math.log(values[SIZE] / other[SIZE])
        if abs(size_gap) > math.log(4):
            continue
        shared = [
            name for name in ratings
            if values[name] is not None and other[name] is not None
        ]
        if not shared or len(shared) * 2 < len(ratings):
            continue
        mismatch = sum(values[name] != other[name] for name in shared) / len(shared)
        distance = abs(size_gap) / math.log(4) + mismatch
        adjusted_effort = other[EFFORT] * math.exp(slope * size_gap)
        candidates.append((distance, other_line, adjusted_effort))

    if len(candidates) >= 5:
        nearest = sorted(candidates)[:5]
        return median(effort for _, _, effort in nearest)
    return None


def main():
    projects, ratings = read_projects()
    ids = Counter(values["idX"] for _, values in projects if values["idX"])
    valid = [
        (line, values) for line, values in projects
        if usable(values.get(SIZE)) and usable(values.get(EFFORT))
    ]
    slope, intercept, cutoff = size_trend(valid)

    print(f"NASA software effort review | {len(projects)} records")
    print("\n1. Records to verify against the source")
    print("Duplicate IDs and unusually high or low effort for the recorded size "
          "are review leads. A large gap alone cannot establish a typo.")
    for project in projects:
        _, values = project
        issues = []
        project_id = values["idX"]
        if not project_id:
            issues.append("missing project ID")
        elif ids[project_id] > 1:
            issues.append("project ID appears on more than one record")
        size, effort = values.get(SIZE), values.get(EFFORT)
        for name, value in (("size", size), ("effort", effort)):
            if value is None:
                issues.append(f"missing {name}")
            elif not usable(value):
                issues.append(f"{name} must be a positive number")
        if usable(size) and usable(effort):
            typical = math.exp(intercept + slope * math.log(size))
            gap = math.log(effort / typical)
            if abs(gap) >= cutoff:
                direction = "above" if gap > 0 else "below"
                issues.append(
                    f"{effort:,.1f} staff-months for {size:g} thousand lines, "
                    f"a factor of {math.exp(abs(gap)):.1f} {direction} "
                    f"the size-based estimate of {typical:,.1f}"
                )
        if issues:
            print(f"  {label(project)} — " + ". ".join(issues) + ".")

    print("\n2. Largest effort differences among similar projects")
    print("Each benchmark is the median effort of the five closest peers after "
          "adjusting for size. Peers must be within a factor of four in size and "
          "share at least half the project ratings. Closeness combines size "
          "and rating differences. Review leads remain eligible as peers.")
    comparisons = []
    unmatched = []
    for project in valid:
        typical = peer_estimate(project, valid, ratings, slope)
        if typical is not None:
            effort = project[1][EFFORT]
            comparisons.append((effort / typical, project, typical))
        else:
            unmatched.append(project)

    for title, results in (
        ("Far more effort (at least twice the benchmark)",
         sorted((item for item in comparisons if item[0] >= 2),
                key=lambda item: -item[0])),
        ("Far less effort (at most half the benchmark)",
         sorted((item for item in comparisons if item[0] <= 0.5),
                key=lambda item: item[0])),
    ):
        print(f"\n{title} — {len(results)} records")
        if not results:
            print("  No projects met this cutoff.")
        for ratio, project, typical in results:
            effort = project[1][EFFORT]
            print(f"  {label(project)} — {effort:,.1f} vs {typical:,.1f} "
                  f"staff-months ({ratio:.2g} times the peer benchmark)")
    print(f"\nPeer benchmarks available for {len(comparisons)} of "
          f"{len(projects)} records.")
    for project in unmatched:
        print(f"  {label(project)} — fewer than five comparable records.")


if __name__ == "__main__":
    main()
