"""Summarize past NASA software projects for budget planning."""

import csv
from collections import Counter
from math import dist
from pathlib import Path
from statistics import median, quantiles


def read_projects(path):
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        projects = []
        for record in reader:
            project = {}
            for name, raw in record.items():
                value = raw.strip()
                project[name] = (
                    None if value in {"?", ""}
                    else float(value) if name[0].isupper()
                    else value
                )
            projects.append(project)
        return reader.fieldnames, projects


def report_top_projects(projects, goals):
    complete = [
        project for project in projects
        if all(project[goal] is not None for goal in goals)
    ]
    print("\nWhich projects delivered the most for the least effort and fewest bugs?")
    if not complete:
        print("No project has all three outcomes recorded.")
        return

    def outcomes(project):
        return tuple(project[goal] * (1 if goal.endswith("+") else -1)
                     for goal in goals)

    def dominates(left, right):
        return all(a >= b for a, b in zip(left, right)) and left != right

    scores = [outcomes(project) for project in complete]
    frontier = [
        project for project, score in zip(complete, scores)
        if not any(dominates(other, score) for other in scores)
    ]
    lows = [min(column) for column in zip(*scores)]
    highs = [max(column) for column in zip(*scores)]

    def distance_to_best(project):
        gaps = [(high - value) / (high - low) if high > low else 0
                for value, low, high in zip(outcomes(project), lows, highs)]
        return dist(gaps, [0] * len(goals))

    ranked = sorted(frontier, key=distance_to_best)
    print(f"{len(frontier)} of {len(complete)} projects are on the trade-off frontier. "
          "For each, no other project matches or beats it on all three outcomes "
          "and improves at least one.")
    if len(complete) < len(projects):
        print(f"{len(projects) - len(complete)} projects lack a recorded outcome.")
    print("Closest to the best observed values, giving each outcome equal weight "
          "after scaling by its observed range:")
    print(f"{'Project':>8} {'KLOC':>10} {'Staff-months':>14} {'Defects':>12}")
    for row in ranked[:8]:
        print(f"{row['idX']:>8} {row['Kloc+']:>10,.1f} "
              f"{row['Effort-']:>14,.1f} {row['Defects-']:>12,.0f}")
    if len(ranked) > 8:
        others = ", ".join(row["idX"] for row in ranked[8:])
        print(f"Other frontier project IDs: {others}")
    print("KLOC means thousands of lines of code. Defects are total counts.")


def cluster_projects(projects, features, count):
    ranges = {}
    for name in features:
        if name[0].isupper():
            values = [row[name] for row in projects if row[name] is not None]
            ranges[name] = max(values) - min(values) if values else 0

    def distance(left, right):
        differences = []
        for name in features:
            a, b = left[name], right[name]
            if a is None or b is None:
                continue
            if name in ranges:
                differences.append(abs(a - b) / ranges[name] if ranges[name] else 0)
            else:
                differences.append(a != b)
        return sum(differences) / len(differences) if differences else 1.0

    indices = range(len(projects))
    distances = [[distance(left, right) for right in projects] for left in projects]
    for i in indices:
        distances[i][i] = 0.0

    def cost(medoids):
        return sum(min(row[index] for index in medoids) for row in distances)

    medoids = []
    for _ in range(min(count, len(projects))):
        candidate = min((i for i in indices if i not in medoids),
                        key=lambda i: cost(medoids + [i]))
        medoids.append(candidate)

    while True:
        best = medoids
        best_cost = cost(medoids)
        for position in range(len(medoids)):
            for candidate in indices:
                if candidate in medoids:
                    continue
                proposal = medoids.copy()
                proposal[position] = candidate
                trial_cost = cost(proposal)
                if trial_cost < best_cost - 1e-10:
                    best, best_cost = proposal, trial_cost
        if best == medoids:
            break
        medoids = best

    groups = {index: [] for index in medoids}
    for i, row in enumerate(projects):
        closest = min(medoids, key=lambda j: (distances[i][j], i != j, j))
        groups[closest].append(row)
    return [(projects[index], group) for index, group in groups.items()]


def values(rows, name):
    return [row[name] for row in rows if row[name] is not None]


def report_project_types(projects, features):
    labels = {
        "prec": "precedent", "flex": "development flexibility",
        "resl": "architecture and risk resolution", "team": "team cohesion",
        "pmat": "process maturity", "rely": "required reliability",
        "data": "database size", "cplx": "product complexity",
        "ruse": "required reuse", "docu": "documentation needs",
        "time": "execution-time constraint", "stor": "storage constraint",
        "pvol": "platform volatility", "acap": "analyst capability",
        "pcap": "programmer capability", "pcon": "personnel continuity",
        "apex": "application experience", "plex": "platform experience",
        "ltex": "language and tool experience", "tool": "software tooling",
        "site": "multisite development", "sced": "schedule rating",
    }
    ratings = {
        "vl": "very low", "l": "low", "n": "nominal", "h": "high",
        "vh": "very high", "xh": "extra high",
    }

    def share(rows, name, rating):
        observed = values(rows, name)
        return observed.count(rating) / len(observed) if observed else 0

    def typical(rows, name):
        observed = values(rows, name)
        return f"{median(observed):,.1f}" if observed else "unavailable"

    print("\nWhich project types should we budget for differently?")
    print("Four groups based on similar planning ratings. Each rating gets equal "
          "weight, and missing ratings are skipped in each comparison.")
    print("Use the median effort as a historical baseline and the 75th percentile "
          "as a higher-effort planning reference. Check the typical size and "
          "defect count alongside those figures.")
    groups = cluster_projects(projects, features, 4)
    groups.sort(key=lambda item: median(values(item[1], "Effort-"))
                if values(item[1], "Effort-") else float("inf"))
    for representative, rows in groups:
        descriptors = []
        for name in features:
            rating = representative[name]
            if rating is None or name[0].isupper():
                continue
            local = share(rows, name, rating)
            lift = local - share(projects, name, rating)
            descriptors.append((local >= 0.5, lift,
                                f"{ratings.get(rating, rating)} {labels.get(name, name)}"))
        descriptors.sort(reverse=True)
        title = ", ".join(item[2] for item in descriptors[:2]).capitalize()
        effort = values(rows, "Effort-")
        upper = (f"{quantiles(effort, n=4, method='inclusive')[2]:,.1f}"
                 if len(effort) >= 2 else "unavailable")
        print(f"\n{title} ({len(rows)} projects, example project {representative['idX']})")
        print(f"  Effort in staff-months: {typical(rows, 'Effort-')} median, "
              f"{upper} at the 75th percentile ({len(effort)} recorded)")
        print(f"  Median size: {typical(rows, 'Kloc+')} KLOC. "
              f"Median defects: {typical(rows, 'Defects-')}.")
        print("  Project IDs: " + ", ".join(row["idX"] for row in rows))


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    headers, projects = read_projects(path)
    goals = [name for name in headers if name.endswith(("+", "-"))]
    features = [name for name in headers if not name.endswith(("X", "+", "-"))]
    id_counts = Counter(row["idX"] for row in projects)
    for position, row in enumerate(projects, start=2):
        if id_counts[row["idX"]] > 1:
            row["idX"] = f"{row['idX']} (CSV line {position})"
    print(f"NASA software project benchmarks from {len(projects)} past projects")
    if any(count > 1 for count in id_counts.values()):
        print("Repeated project IDs are shown with their CSV line numbers.")
    report_top_projects(projects, goals)
    report_project_types(projects, features)


if __name__ == "__main__":
    main()
