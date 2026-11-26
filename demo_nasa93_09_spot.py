"""Review NASA93 records and compare staffing effort with similar projects."""

import csv
from collections import Counter
from math import exp, isfinite, log
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
PEER_COUNT = 5
SURPRISE_FACTOR = 2


def load_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source, skipinitialspace=True)
        drivers = [name for name in reader.fieldnames if name[-1] not in "X+-"]
        projects = []
        issues = []
        for raw in reader:
            project = {}
            for name, cell in raw.items():
                value = cell.strip()
                if value in ("", "?"):
                    value = None
                elif name[0].isupper() and not name.endswith("X"):
                    try:
                        value = float(value)
                        if not isfinite(value):
                            raise ValueError
                    except ValueError:
                        issues.append(f"CSV line {reader.line_num}: invalid {name} value {cell!r}.")
                        value = None
                project[name] = value
            project["line"] = reader.line_num
            projects.append(project)
    return projects, drivers, issues


def label(project):
    return f"Project {project['idX'] or '(missing ID)'} (CSV line {project['line']})"


def positive(project, name):
    value = project[name]
    return value is not None and value > 0


def review_records(projects, issues):
    counts = Counter(p["idX"] for p in projects)
    for project in projects:
        if project["idX"] is not None and counts[project["idX"]] > 1:
            issues.append(f"{label(project)}: repeated ID. Check which record this ID belongs to.")
        for name, unit in (("Kloc+", "size"), ("Effort-", "effort"), ("Defects-", "defects")):
            value = project[name]
            if value is None:
                issues.append(f"{label(project)}: missing or unusable {unit}.")
            elif value < 0 or (value == 0 and name != "Defects-"):
                issues.append(f"{label(project)}: check recorded {unit} of {value:g}.")

    for name, units in (("Effort-", "staff-months"), ("Defects-", "defects")):
        rates = [
            (p, p[name] / p["Kloc+"])
            for p in projects if positive(p, name) and positive(p, "Kloc+")
        ]
        if not rates:
            continue
        logs = [log(rate) for _, rate in rates]
        middle = median(logs)
        spread = 1.4826 * median(abs(value - middle) for value in logs)
        if spread == 0:
            continue
        for project, rate in sorted(rates, key=lambda item: -abs(log(item[1]) - middle)):
            if abs(log(rate) - middle) > 3.5 * spread:
                issues.append(
                    f"{label(project)}: {project[name]:,.4g} {units} for "
                    f"{project['Kloc+']:g} thousand lines ({rate:.1f} {units} per "
                    f"thousand lines vs. a dataset median of {exp(middle):.1f})."
                )
    return issues


def peer_comparisons(projects, drivers):
    eligible = [p for p in projects if positive(p, "Kloc+") and positive(p, "Effort-")]
    # Relative size matters more than absolute line-count differences.
    sizes = {p["line"]: log(p["Kloc+"]) for p in eligible}
    if not sizes:
        return []
    size_span = max(sizes.values()) - min(sizes.values())
    numeric_spans = {}
    for name in drivers:
        if name[0].isupper():
            values = [p[name] for p in eligible if p[name] is not None]
            numeric_spans[name] = max(values) - min(values) if values else 0

    comparisons = []
    for project in eligible:
        distances = []
        for peer in eligible:
            if peer is project or (project["idX"] is not None and peer["idX"] == project["idX"]):
                continue
            differences = []
            for name in drivers:
                left, right = project[name], peer[name]
                if left is None or right is None:
                    continue
                if name in numeric_spans:
                    span = numeric_spans[name]
                    differences.append(abs(left - right) / span if span else 0)
                else:
                    differences.append(float(left != right))
            if not differences or len(differences) * 2 < len(drivers):
                continue
            size_gap = abs(sizes[project["line"]] - sizes[peer["line"]])
            distance = sum(differences) / len(differences) + (size_gap / size_span if size_span else 0)
            distances.append((distance, size_gap, peer["line"], peer))
        if len(distances) < PEER_COUNT:
            continue
        peers = [item[-1] for item in sorted(distances)[:PEER_COUNT]]
        typical = project["Kloc+"] * median(peer["Effort-"] / peer["Kloc+"] for peer in peers)
        comparisons.append((project["Effort-"] / typical, project, typical, peers))
    return comparisons


def main():
    projects, drivers, issues = load_projects()
    print(f"NASA93 staffing review | {len(projects)} project records\n")
    print("1. Records to check against the source")
    print("Check repeated IDs and unusually high or low effort or defect counts for the code size.")
    print("Unusual rates can reflect real projects, so verify the source before correcting a record.")
    for issue in review_records(projects, issues) or ["No records met the review criteria."]:
        print(f"  {issue}")

    comparisons = peer_comparisons(projects, drivers)
    print("\n2. Projects that used much more or less effort than their peers")
    print(f"Compared {len(comparisons)} of {len(projects)} records. For each project, the five")
    print("closest peers were selected by code size and project ratings, without using effort")
    print("or defects. The benchmark is the peers’ median effort per thousand lines,")
    print("scaled to the project’s size. Listed projects used at least twice or at most")
    print("half that benchmark. Figures are in staff-months.")
    for higher in (True, False):
        print("\n  Much more effort" if higher else "\n  Much less effort")
        flagged = [
            item for item in comparisons
            if (item[0] >= SURPRISE_FACTOR if higher else item[0] <= 1 / SURPRISE_FACTOR)
        ]
        for ratio, project, typical, peers in sorted(
            flagged, key=lambda item: item[0], reverse=higher
        ):
            peer_ids = ", ".join(peer["idX"] or f"line {peer['line']}" for peer in peers)
            print(
                f"    {label(project)}: {project['Effort-']:,.1f} used vs. "
                f"{typical:,.1f} typical ({ratio:.2f}×); peer IDs {peer_ids}."
            )
        if not flagged:
            print("    No projects met this threshold.")


if __name__ == "__main__":
    main()
