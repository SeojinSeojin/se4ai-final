"""Review unusual NASA93 records and compare effort with similar projects."""

import csv
import math
from itertools import combinations
from pathlib import Path
from statistics import median


SIZE = "Kloc+"
EFFORT = "Effort-"
DEFECTS = "Defects-"
PEER_COUNT = 7
MIN_PEERS = 3
SIZE_WINDOW = math.log(3)
EFFORT_THRESHOLD = 3


def read_projects(path):
    projects = []
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        columns = [name for name in reader.fieldnames if not name.endswith("X")]
        for row in reader:
            values = {}
            for name in columns:
                raw = row[name].strip()
                if raw in {"?", ""}:
                    values[name] = None
                elif name[0].isupper():
                    try:
                        number = float(raw)
                    except ValueError:
                        number = math.nan
                    values[name] = number
                else:
                    values[name] = raw
            label = f"Project {row['idX'].strip()} (CSV line {reader.line_num})"
            projects.append((label, values))
    drivers = [
        name for name in columns
        if not name.endswith(("+", "-"))
        and len({values[name] for _, values in projects if values[name] is not None}) > 1
    ]
    return projects, drivers


def usable(value, minimum):
    return value is not None and math.isfinite(value) and value >= minimum


def size_usable(values):
    return usable(values[SIZE], 0) and values[SIZE] > 0


def effort_usable(values):
    return usable(values[EFFORT], 0) and values[EFFORT] > 0


def log_points(projects, outcome):
    points = []
    for label, values in projects:
        valid_outcome = (effort_usable(values) if outcome == EFFORT
                         else usable(values[outcome], 0))
        if size_usable(values) and valid_outcome:
            amount = values[outcome]
            logged = math.log(amount) if outcome == EFFORT else math.log1p(amount)
            points.append((label, math.log(values[SIZE]), logged))
    return points


def robust_trend(points):
    """Fit a line using the median slope and median intercept."""
    slopes = [
        (y2 - y1) / (x2 - x1)
        for (_, x1, y1), (_, x2, y2) in combinations(points, 2)
        if x1 != x2
    ]
    slope = median(slopes) if slopes else 0
    return slope, median(y - slope * x for _, x, y in points)


def review_records(projects):
    print("Records to verify against the source")
    findings = []
    for label, values in projects:
        for name, valid in ((SIZE, size_usable(values)),
                            (EFFORT, effort_usable(values)),
                            (DEFECTS, usable(values[DEFECTS], 0))):
            if values[name] is not None and not valid:
                findings.append(f"{label} has an invalid {name[:-1]} value.")

    for outcome, units in ((EFFORT, "staff-months"), (DEFECTS, "defects")):
        points = log_points(projects, outcome)
        for label, size, actual in points:
            others = [point for point in points if point[0] != label]
            if len(others) < MIN_PEERS:
                continue
            slope, intercept = robust_trend(others)
            errors = [y - (slope * x + intercept) for _, x, y in others]
            spread = 1.4826 * median(abs(error) for error in errors)
            expected = slope * size + intercept
            deviation = actual - expected
            if abs(deviation) > max(math.log(3), 3.5 * spread):
                from_log = math.exp if outcome == EFFORT else math.expm1
                print_actual = from_log(actual)
                print_expected = max(0, from_log(expected))
                findings.append(
                    f"{label} reports {print_actual:,.1f} {units} for "
                    f"{math.exp(size):,.1f} thousand lines of code. "
                    f"The size-based trend suggests about {print_expected:,.1f}."
                )

    seen = {}
    for label, _ in projects:
        project_id = label.split(" (CSV line", 1)[0]
        if project_id in seen:
            findings.append(f"{label} shares an ID with {seen[project_id]}. Check both records.")
        else:
            seen[project_id] = label

    for finding in findings:
        print(f"  {finding}")
    if not findings:
        print("  No records met the review threshold.")
    print("  Unusual values can be real. Verify them before changing the data.")


def compare_effort(projects, drivers):
    print("\nProjects using much more or much less effort than similar work")
    print("  Peers are within threefold of the project's code size and are ranked")
    print("  by size and matching project ratings. The baseline is the median")
    print("  effort of up to seven peers, adjusted to the project's size.")
    points = log_points(projects, EFFORT)
    values_by_label = dict(projects)
    results = []
    comparable = {label for label, _, _ in points}
    skipped = [f"{label} has missing or invalid size or effort."
               for label, _ in projects if label not in comparable]
    for label, size, effort in points:
        others = [point for point in points if point[0] != label]
        values = values_by_label[label]
        peers = []
        for other_label, other_size, other_effort in others:
            size_gap = abs(size - other_size)
            if size_gap > SIZE_WINDOW:
                continue
            other_values = values_by_label[other_label]
            matches = [
                values[name] == other_values[name]
                for name in drivers
                if values[name] is not None and other_values[name] is not None
            ]
            rating_gap = 1 - sum(matches) / len(matches) if matches else 1
            distance = size_gap / SIZE_WINDOW + rating_gap
            peers.append((distance, other_label, other_size, other_effort))
        if len(peers) < MIN_PEERS:
            skipped.append(f"{label} has fewer than {MIN_PEERS} peers in its size range.")
            continue
        slope, _ = robust_trend(others)
        nearest = sorted(peers)[:PEER_COUNT]
        baseline = median(y + slope * (size - x) for _, _, x, y in nearest)
        results.append((effort - baseline, label, math.exp(effort),
                        math.exp(baseline), len(nearest)))

    threshold = math.log(EFFORT_THRESHOLD)
    for direction, title in ((1, "More"), (-1, "Less")):
        print(f"\n  {title} effort (at least a factor of {EFFORT_THRESHOLD})")
        outliers = sorted(
            (result for result in results if direction * result[0] >= threshold),
            key=lambda result: -direction * result[0],
        )
        for gap, label, actual, expected, count in outliers:
            comparison = (f"{math.exp(gap):.1f} times the baseline" if direction == 1
                          else f"{100 * math.exp(gap):.1f}% of the baseline")
            print(f"    {label}: {actual:,.1f} vs. {expected:,.1f} staff-months "
                  f"({comparison}, {count} peers).")
        if not outliers:
            print("    None met the threshold.")
    print(f"\n  Compared {len(results)} of {len(projects)} records.")
    for reason in skipped:
        print(f"  {reason} Skipped.")


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    projects, drivers = read_projects(path)
    print(f"NASA93 software effort review ({len(projects)} records)\n")
    review_records(projects)
    compare_effort(projects, drivers)


if __name__ == "__main__":
    main()
