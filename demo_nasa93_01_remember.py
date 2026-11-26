"""Compare historical NASA projects and summarize their budgeting profiles."""

import csv
from collections import Counter
from itertools import combinations
from math import dist
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
DRIVERS = {
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size",
    "cplx": "product complexity",
    "time": "execution-time constraint",
    "stor": "storage constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
    "sced": "required schedule",
}
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def read_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source, skipinitialspace=True)
        columns = reader.fieldnames
        projects = []
        for record in reader:
            project = {}
            for name, raw in record.items():
                value = raw.strip()
                if value == "?":
                    project[name] = None
                else:
                    project[name] = float(value) if name[0].isupper() else value
            projects.append(project)
    return columns, projects


def scale_for(columns, projects):
    scales = {}
    for name in columns:
        values = [row[name] for row in projects if row[name] is not None]
        if values and name[0].isupper():
            scales[name] = min(values), max(values)
    return scales


def normalize(value, limits):
    low, high = limits
    return (value - low) / (high - low) if high > low else 0.0


def dominates(left, right):
    return all(a >= b for a, b in zip(left, right)) and left != right


def show_standouts(columns, projects):
    goals = [name for name in columns if name.endswith(("+", "-"))]
    complete = [i for i, row in enumerate(projects)
                if all(row[name] is not None for name in goals)]
    scales = scale_for(goals, [projects[i] for i in complete])
    scores = {}
    for i in complete:
        scores[i] = tuple(
            normalize(projects[i][name], scales[name]) if name.endswith("+")
            else 1 - normalize(projects[i][name], scales[name])
            for name in goals
        )
    front = [i for i in complete
             if not any(dominates(other, scores[i]) for other in scores.values())]
    ideal = (1,) * len(goals)
    front.sort(key=lambda i: (dist(scores[i], ideal), i))

    print("1. Which past projects delivered the best trade-offs?")
    print(f"{len(front)} of {len(complete)} projects with all three outcomes are on the trade-off frontier.")
    print("Each has no peer that delivered at least as much code with at most as much effort")
    print("and at most as many defects, while improving on at least one measure.")
    if front:
        best = projects[front[0]]
        print(f"Project {best['idX']} is the best balanced under equal weighting after")
        print("scaling each outcome to its observed range. It appears first below.")
    print("KLOC means thousands of lines of code. Record is the 1-based data row (after the header).")
    print(f"{'Project ID':>10} {'Record':>7} {'KLOC':>10} {'Staff-months':>14} {'Defects':>12}")
    for i in front:
        row = projects[i]
        print(f"{row['idX']:>10} {i + 1:7d} {row['Kloc+']:10,.1f}"
              f" {row['Effort-']:14,.1f} {row['Defects-']:12,.0f}")


def driver_distances(columns, projects):
    inputs = [name for name in columns if not name.endswith(("+", "-", "X"))]
    varying = [name for name in inputs
               if len({row[name] for row in projects if row[name] is not None}) > 1]
    scales = scale_for(varying, projects)
    distances = [[0.0] * len(projects) for _ in projects]
    for i, j in combinations(range(len(projects)), 2):
        differences = []
        for name in varying:
            a, b = projects[i][name], projects[j][name]
            if a is None or b is None:
                continue
            if name in scales:
                low, high = scales[name]
                differences.append(abs(a - b) / (high - low))
            else:
                differences.append(float(a != b))
        distances[i][j] = distances[j][i] = (
            sum(differences) / len(differences) if differences else 1.0
        )
    return varying, distances


def group_projects(distances, count):
    """Fit k-medoids using greedy seeds and improving single swaps."""
    indices = range(len(distances))

    def cost(medoids):
        return sum(min(row[m] for m in medoids) for row in distances)

    medoids = []
    for _ in range(count):
        medoids.append(min((i for i in indices if i not in medoids),
                           key=lambda i: (cost(medoids + [i]), i)))
    while True:
        candidates = (
            medoids[:slot] + [i] + medoids[slot + 1:]
            for slot in range(count) for i in indices if i not in medoids
        )
        best = min(candidates, key=cost)
        if cost(best) >= cost(medoids) - 1e-10:
            break
        medoids = best
    groups = {m: [m] for m in medoids}
    for i in indices:
        if i not in groups:
            nearest = min(medoids, key=lambda m: (distances[i][m], m))
            groups[nearest].append(i)
    return groups


def typical(rows, column):
    values = [row[column] for row in rows if row[column] is not None]
    return median(values) if values else None


def number(value):
    return f"{value:,.1f}" if value is not None else "unavailable"


def show_groups(columns, projects):
    drivers, distances = driver_distances(columns, projects)
    groups = group_projects(distances, count=4)
    print("\n2. What kinds of projects should we budget for differently?")
    print(f"Four groups cover all {len(projects)} projects. Groups are based on similar cost-driver")
    print("ratings. Size, effort and defects are summarized after grouping.")
    print("Use the median effort as a historical starting point for projects of comparable size.")
    print("The observed effort range shows how widely actual effort varied within each type.")

    # Names describe the distinguishing ratings of the fitted NASA93 groups.
    names = {
        1: "Nominal application experience and storage constraints",
        18: "Standard schedule with strong analyst capability",
        71: "Tight storage and shorter schedules",
        79: "Very complex software on standard schedules",
    }
    ordered = sorted(groups.items(), key=lambda item: typical(
        [projects[i] for i in item[1]], "Effort-") or 0)
    for group_number, (representative, members) in enumerate(ordered):
        rows = [projects[i] for i in members]
        title = names.get(representative + 1, f"Type {group_number + 1}")
        print(f"\n{title} ({len(rows)} projects)")
        traits = []
        for name in drivers:
            local = Counter(row[name] for row in rows if row[name] is not None)
            overall = Counter(row[name] for row in projects if row[name] is not None)
            if local:
                value, count = local.most_common(1)[0]
                lift = count / local.total() - overall[value] / overall.total()
                traits.append((lift, name, value, count))
        for _, name, value, count in sorted(traits, reverse=True)[:3]:
            print(f"  {DRIVERS.get(name, name).capitalize()} is {LEVELS.get(value, value)}"
                  f" in {count} of {len(rows)} projects.")
        print(f"  Medians   {number(typical(rows, 'Kloc+'))} KLOC, "
              f"{number(typical(rows, 'Effort-'))} staff-months, "
              f"{number(typical(rows, 'Defects-'))} defects")
        efforts = [row["Effort-"] for row in rows if row["Effort-"] is not None]
        if efforts:
            print(f"  Effort ranged from {number(min(efforts))} to "
                  f"{number(max(efforts))} staff-months.")
        print(f"  Representative project {projects[representative]['idX']}"
              f" (record {representative + 1})")
        print("  Member records " + ", ".join(str(i + 1) for i in sorted(members)))


def main():
    columns, projects = read_projects()
    show_standouts(columns, projects)
    show_groups(columns, projects)


if __name__ == "__main__":
    main()
