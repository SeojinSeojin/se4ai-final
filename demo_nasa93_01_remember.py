"""Compare historical NASA software projects and summarize budget peers."""

import csv
from collections import Counter
from math import log1p, sqrt
from pathlib import Path
from statistics import median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, BUGS = "Kloc+", "Effort-", "Defects-"
TYPE_COUNT = 4
DRIVER_NAMES = {
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size",
    "cplx": "software complexity",
    "time": "execution-time constraint",
    "stor": "storage constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool use",
    "sced": "required schedule",
}
RATINGS = dict(zip(("vl", "l", "n", "h", "vh", "xh"),
                   ("very low", "low", "nominal", "high", "very high", "extra high")))


def read_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        headers = reader.fieldnames
        projects = []
        for row in reader:
            project = {}
            for name in headers:
                value = row[name].strip()
                project[name] = (None if value == "?" else
                                 float(value) if name[0].isupper() else value)
            projects.append(project)
    return headers, projects


def log_columns(projects, columns):
    scaled = {}
    for name in columns:
        values = [log1p(row[name]) for row in projects if row[name] is not None]
        if not values:
            continue
        low, high = min(values), max(values)
        if high > low:
            scaled[name] = {row[name]: (log1p(row[name]) - low) / (high - low)
                            for row in projects if row[name] is not None}
    return scaled


def show_outcomes(headers, projects, labels):
    goals = [name for name in headers if name.endswith(("+", "-"))]
    complete = [i for i, row in enumerate(projects)
                if all(row[name] is not None for name in goals)]
    outcomes = {i: tuple(projects[i][name] * (1 if name.endswith("+") else -1)
                         for name in goals) for i in complete}
    frontier = [
        i for i in complete
        if not any(other != outcomes[i] and
                   all(a >= b for a, b in zip(other, outcomes[i]))
                   for other in outcomes.values())
    ]
    scales = log_columns([projects[i] for i in complete], goals)

    def gap(i):
        return sqrt(sum((scale[projects[i][name]] - int(name.endswith("+"))) ** 2
                        for name, scale in scales.items()))

    print("Which projects had the best delivery outcomes?")
    print(f"{len(frontier)} of {len(complete)} projects with complete outcomes are on the shortlist.")
    print("For each, no other project delivered at least as much code with at most")
    print("as much effort and as few recorded bugs, while improving on one of those measures.")
    print("Five closest to the historical best on all three measures, weighted equally")
    print("after scaling each on a log scale (so large values do not swamp the comparison):")
    print(f"  {'Project':<22} {'Code (KLOC)':>12} {'Staff-months':>14} {'Bugs':>10}")
    for i in sorted(frontier, key=gap)[:5]:
        row = projects[i]
        print(f"  {labels[i]:<22} {row[SIZE]:>12,.1f} {row[EFFORT]:>14,.1f} {row[BUGS]:>10,.0f}")
    for name, description, unit in [(SIZE, "Most code", "KLOC"),
                                    (EFFORT, "Least effort", "staff-months"),
                                    (BUGS, "Fewest bugs", "bugs")]:
        best = (max if name.endswith("+") else min)(projects[i][name] for i in complete)
        winners = ", ".join(labels[i] for i in complete if projects[i][name] == best)
        amount = f"{best:,.1f}".removesuffix(".0")
        print(f"  {description}: {amount} {unit} (project IDs {winners})")
    print("Full shortlist (project IDs, closest to the historical best first):")
    for start in range(0, len(frontier), 12):
        print("  " + ", ".join(labels[i] for i in sorted(frontier, key=gap)[start:start + 12]))
    if len(complete) < len(projects):
        print(f"  {len(projects) - len(complete)} projects had a missing outcome.")


def project_distances(projects, drivers):
    numeric = log_columns(projects, [SIZE] + [name for name in drivers if name[0].isupper()])
    weights = {SIZE: 1.0}
    weights.update({name: 2 / len(drivers) for name in drivers})
    distances = [[0.0] * len(projects) for _ in projects]
    for i, row in enumerate(projects):
        for j in range(i):
            other = projects[j]
            weighted_gap = weight_seen = 0
            for name, weight in weights.items():
                a, b = row[name], other[name]
                if a is None or b is None:
                    continue
                difference = abs(numeric[name][a] - numeric[name][b]) if name in numeric else a != b
                weighted_gap += weight * difference
                weight_seen += weight
            distances[i][j] = distances[j][i] = weighted_gap / weight_seen if weight_seen else 1.0
    return distances


def find_groups(distances):
    """Choose real projects as representatives by minimizing member distances."""
    indices = range(len(distances))

    def cost(medoids):
        return sum(min(row[i] for i in medoids) for row in distances)

    medoids = []
    for _ in range(TYPE_COUNT):
        medoids.append(min((i for i in indices if i not in medoids),
                           key=lambda i: cost(medoids + [i])))
    while True:
        best = min((medoids[:slot] + [i] + medoids[slot + 1:]
                    for slot in range(len(medoids)) for i in indices if i not in medoids),
                   key=cost)
        if cost(best) >= cost(medoids) - 1e-9:
            break
        medoids = best
    groups = {i: [i] for i in medoids}
    for i in indices:
        if i not in groups:
            groups[min(medoids, key=lambda m: distances[i][m])].append(i)
    return groups


def values(rows, name):
    return [row[name] for row in rows if row[name] is not None]


def show_groups(headers, projects, labels):
    drivers = [name for name in headers if not name.endswith(("X", "+", "-"))
               and len(set(values(projects, name))) > 1]
    groups = find_groups(project_distances(projects, drivers))
    print("\nFour project types for budgeting")
    print("Grouped by historical code size (one-third of the comparison) and varying")
    print("planning ratings (two-thirds, comparing exact rating matches). Staff effort")
    print("and bugs are historical outcomes used to summarize each group.")
    print("Use the median as a historical starting point and the middle-half effort")
    print("range to gauge spread. Match new work using estimated size and planning ratings.")
    ordered = sorted(groups, key=lambda m: median(values([projects[i] for i in groups[m]], SIZE)))
    size_names = ("Smallest", "Smaller", "Larger", "Largest")
    for size_name, medoid in zip(size_names, ordered):
        members = groups[medoid]
        rows = [projects[i] for i in members]
        profiles = []
        for name in drivers:
            if name not in DRIVER_NAMES:
                continue
            counts = Counter(values(rows, name))
            if counts:
                rating, count = counts.most_common(1)[0]
                if count * 2 > len(rows):
                    overall = values(projects, name)
                    lift = count / len(rows) - overall.count(rating) / len(projects)
                    profiles.append((lift, name, rating, count))
        profiles.sort(reverse=True)
        traits = [f"{RATINGS.get(rating, rating)} {DRIVER_NAMES[name]} ({count}/{len(rows)})"
                  for _, name, rating, count in profiles[:2]]
        title = f"{size_name} codebases"
        if traits:
            _, name, rating, _ = profiles[0]
            title += f" with {RATINGS.get(rating, rating)} {DRIVER_NAMES[name]}"
        effort = values(rows, EFFORT)
        print(f"\n{title} ({len(rows)} projects, example project {labels[medoid]})")
        print(f"  Median size {median(values(rows, SIZE)):,.1f} KLOC, "
              f"effort {median(effort):,.1f} staff-months, "
              f"and {median(values(rows, BUGS)):,.0f} recorded bugs.")
        if len(effort) >= 2:
            lower, _, upper = quantiles(effort, n=4, method="inclusive")
            print(f"  Middle half of effort: {lower:,.1f} to {upper:,.1f} staff-months.")
        if traits:
            print("  Common ratings: " + ", ".join(traits) + ".")
        print("  Projects: " + ", ".join(labels[i] for i in sorted(members)))


def main():
    headers, projects = read_projects()
    id_counts = Counter(row["idX"] for row in projects)
    labels = [f"{row['idX']} (record {i + 1})" if id_counts[row["idX"]] > 1 else row["idX"]
              for i, row in enumerate(projects)]
    print(f"NASA software project history | {len(projects)} records")
    print("KLOC means thousands of lines of code.\n")
    show_outcomes(headers, projects, labels)
    show_groups(headers, projects, labels)
    print("\nProject IDs come from the source. Repeated IDs include their data record number.")


if __name__ == "__main__":
    main()
