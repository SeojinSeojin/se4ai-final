"""Screen NASA93 records and compare logged effort with similar projects."""

import csv
import math
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
EFFORT = "Effort-"
DEFECTS = "Defects-"
MIN_PEERS = 3
MAX_PEERS = 7
EFFORT_FACTOR = 3


def read_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        drivers = [name for name in reader.fieldnames if not name.endswith(("+", "-", "X"))]
        projects = []
        for row in reader:
            project = {}
            for name, raw in row.items():
                value = raw.strip()
                if value in {"?", ""}:
                    project[name] = None
                elif name[0].isupper():
                    project[name] = float(value)
                else:
                    project[name] = value
            projects.append(project)
    return projects, drivers


def screen_records(projects):
    issues = {row["idX"]: [] for row in projects}
    for row in projects:
        for field, label in ((SIZE, "code size"), (EFFORT, "effort"), (DEFECTS, "defect count")):
            value = row[field]
            if value is None:
                issues[row["idX"]].append(f"missing {label}")
            elif not math.isfinite(value) or value < 0 or (field != DEFECTS and value == 0):
                issues[row["idX"]].append(f"invalid {label} ({value:g})")

    for field, unit in ((EFFORT, "staff-months"), (DEFECTS, "defects")):
        rates = []
        for row in projects:
            size, value = row[SIZE], row[field]
            if size is not None and value is not None and math.isfinite(size) and math.isfinite(value):
                if size > 0 and value > 0:
                    rates.append((row["idX"], value / size))
        if not rates:
            continue
        logs = [math.log(rate) for _, rate in rates]
        middle = median(logs)
        spread = 1.4826 * median(abs(value - middle) for value in logs)
        for (project_id, rate), log_rate in zip(rates, logs):
            if spread > 0 and abs(log_rate - middle) > 3.5 * spread:
                direction = "high" if log_rate > middle else "low"
                issues[project_id].append(
                    f"unusually {direction} {unit} per thousand lines "
                    f"({rate:,.2f} versus a typical {math.exp(middle):,.2f})"
                )
    return issues


def peer_comparisons(projects, drivers):
    usable = [
        row for row in projects
        if all(row[field] is not None and math.isfinite(row[field]) and row[field] > 0
               for field in (SIZE, EFFORT))
    ]
    scales = {}
    for name in drivers:
        if name[0].isupper():
            values = [row[name] for row in usable if row[name] is not None]
            scales[name] = max(values) - min(values) if values else 0

    comparisons = []
    for row in usable:
        candidates = []
        for peer in usable:
            if peer is row:
                continue
            size_gap = abs(math.log2(row[SIZE]) - math.log2(peer[SIZE]))
            if size_gap > 1:
                continue
            gaps = []
            for name in drivers:
                left, right = row[name], peer[name]
                if left is None or right is None:
                    continue
                if name in scales:
                    gaps.append(abs(left - right) / scales[name] if scales[name] else 0)
                else:
                    gaps.append(float(left != right))
            if len(gaps) * 2 < len(drivers):
                continue
            driver_gap = sum(gaps) / len(gaps) if gaps else 0
            candidates.append((size_gap + driver_gap, str(peer["idX"]), peer))
        candidates.sort(key=lambda item: item[:2])
        peers = [peer for _, _, peer in candidates[:MAX_PEERS]]
        if len(peers) >= MIN_PEERS:
            typical = median(peer[EFFORT] for peer in peers)
            comparisons.append((row[EFFORT] / typical, row, typical, peers))
    return comparisons


def main():
    projects, drivers = read_projects()
    issues = screen_records(projects)
    print(f"NASA93 effort review | {len(projects)} projects")
    print("\n1. Records to check for possible data-entry errors")
    print("The screen checks for missing or invalid values and extreme effort or defect")
    print("counts for the amount of code. Check flagged values against the original records.")
    flagged = [row for row in projects if issues[row["idX"]]]
    for row in flagged:
        details = ", ".join(issues[row["idX"]])
        print(f"  Project {row['idX']} (size {row[SIZE]}, effort {row[EFFORT]}, "
              f"defects {row[DEFECTS]}) — {details}.")
    if not flagged:
        print("  No records met the screening criteria.")

    print("\n2. Projects that used far more or far less effort than similar projects")
    print("Each comparison uses the median logged effort of up to seven other projects.")
    print("Peers are within a factor of two in code size and ranked by size and project")
    print("ratings. Effort and defects do not enter the ranking. A threefold gap is flagged.")
    comparisons = peer_comparisons(projects, drivers)
    print(f"Compared {len(comparisons)} of {len(projects)} projects with at least three peers.")
    groups = (
        ("Far more effort", sorted(
            (item for item in comparisons if item[0] >= EFFORT_FACTOR),
            key=lambda item: -item[0],
        )),
        ("Far less effort", sorted(
            (item for item in comparisons if item[0] <= 1 / EFFORT_FACTOR),
            key=lambda item: item[0],
        )),
    )
    for heading, group in groups:
        print(f"\n{heading}")
        if not group:
            print("  No projects met the threefold cutoff.")
        for ratio, row, typical, peers in group:
            peer_ids = ", ".join(str(peer["idX"]) for peer in peers)
            marker = " [check source record]" if issues[row["idX"]] else ""
            print(f"  Project {row['idX']}{marker} — {row[EFFORT]:,.1f} staff-months "
                  f"versus {typical:,.1f} for peers ({ratio:.2f}× peer median). "
                  f"Peer IDs {peer_ids}.")


if __name__ == "__main__":
    main()
