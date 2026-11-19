"""Compare NASA93 project outcomes and group projects for early budgeting."""

import csv
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import median, quantiles


DRIVERS = {
    "pmat": "process maturity", "rely": "required reliability",
    "data": "database size", "cplx": "complexity", "time": "runtime constraint",
    "stor": "storage constraint", "pvol": "platform volatility",
    "acap": "analyst capability", "pcap": "programmer capability",
    "apex": "application experience", "plex": "platform experience",
    "ltex": "language and tool experience", "tool": "tool support",
    "sced": "schedule rating",
}
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def read_projects(path):
    with path.open(newline="") as source:
        reader = csv.DictReader(source)
        columns = [name for name in reader.fieldnames if not name.endswith("X")]
        projects = []
        for record in reader:
            project = {"idX": record["idX"].strip()}
            for name in columns:
                value = record[name].strip()
                project[name] = (
                    None if value == "?" else float(value) if name[0].isupper() else value
                )
            projects.append(project)
    return projects, columns


def outcome_front(projects, goals):
    complete = [
        i for i, row in enumerate(projects)
        if all(row[name] is not None for name in goals)
    ]
    scores = {
        i: tuple(projects[i][name] * (1 if name.endswith("+") else -1)
                 for name in goals)
        for i in complete
    }

    def dominates(left, right):
        return left != right and all(a >= b for a, b in zip(left, right))

    front = [i for i in complete
             if not any(dominates(other, scores[i]) for other in scores.values())]
    # Average the three percentile ranks, giving ties their midpoint rank.
    rankings = [Counter(values) for values in zip(*scores.values())]

    def rank(i):
        return sum(
            sum(count for value, count in counts.items() if value < score)
            + counts[score] / 2
            for score, counts in zip(scores[i], rankings)
        )

    return sorted(front, key=lambda i: (-rank(i), i)), len(complete)


def driver_distances(projects, inputs):
    ranges = {}
    for name in inputs:
        values = {row[name] for row in projects if row[name] is not None}
        if len(values) > 1:
            ranges[name] = max(values) - min(values) if name[0].isupper() else None

    distances = [[0.0] * len(projects) for _ in projects]
    for i, j in combinations(range(len(projects)), 2):
        differences = []
        for name, span in ranges.items():
            left, right = projects[i][name], projects[j][name]
            if left is not None and right is not None:
                differences.append(abs(left - right) / span if span else left != right)
        distance = sum(differences) / len(differences) if differences else 1.0
        distances[i][j] = distances[j][i] = distance
    return distances, list(ranges)


def cluster_projects(distances, count):
    indices = range(len(distances))

    def cost(medoids):
        return sum(min(row[i] for i in medoids) for row in distances)

    medoids = []
    for _ in range(count):
        medoids.append(min((i for i in indices if i not in medoids),
                           key=lambda i: cost([*medoids, i])))

    while True:
        current = cost(medoids)
        best = current
        replacement = medoids
        for position in range(count):
            for candidate in indices:
                if candidate not in medoids:
                    trial = medoids.copy()
                    trial[position] = candidate
                    trial_cost = cost(trial)
                    if trial_cost < best - 1e-12:
                        best, replacement = trial_cost, trial
        if best == current:
            break
        medoids = replacement

    groups = {i: [i] for i in medoids}
    for i in indices:
        if i not in groups:
            closest = min(medoids, key=lambda j: (distances[i][j], j))
            groups[closest].append(i)
    return sorted(groups.items(), key=lambda pair: (-len(pair[1]), pair[0]))


def describe_group(projects, members, inputs):
    traits = []
    for name in inputs:
        if name[0].isupper():
            continue
        values = [projects[i][name] for i in members if projects[i][name] is not None]
        if values:
            level, count = Counter(values).most_common(1)[0]
            overall = [row[name] for row in projects if row[name] is not None]
            share = count / len(values)
            lift = share - overall.count(level) / len(overall)
            phrase = f"{LEVELS.get(level, level)} {DRIVERS.get(name, name)}"
            traits.append((lift, share, phrase, count, len(values)))
    return sorted(traits, reverse=True)[:3]


def budget_summary(projects, members, name):
    values = [projects[i][name] for i in members if projects[i][name] is not None]
    if len(values) < 2:
        return f"{values[0]:,.1f} (one record)" if values else "no records"
    low, _, high = quantiles(values, n=4, method="inclusive")
    return f"{median(values):,.1f} (middle half {low:,.1f}–{high:,.1f})"


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    projects, columns = read_projects(path)
    goals = [name for name in columns if name.endswith(("+", "-"))]
    inputs = [name for name in columns if name not in goals]
    repeated_ids = {key for key, count in Counter(row["idX"] for row in projects).items()
                    if count > 1}

    def label(i):
        project_id = projects[i]["idX"]
        return f"{project_id} [record {i + 1}]" if project_id in repeated_ids else project_id

    print("1. Which past projects delivered the strongest results?")
    front, complete_count = outcome_front(projects, goals)
    print(f"{len(front)} of {complete_count} projects with all three outcomes are on the shortlist.")
    print("For each, no peer matched or beat it on all three outcomes and improved at least one.")
    if front:
        largest = max(front, key=lambda i: projects[i]["Kloc+"])
        fewest_defects = min(front, key=lambda i: projects[i]["Defects-"])
        lowest_effort = min(projects[i]["Effort-"] for i in front)
        cheapest = ", ".join(label(i) for i in front
                             if projects[i]["Effort-"] == lowest_effort)
        print(f"Most software: ID {label(largest)}. Fewest defects: ID {label(fewest_defects)}.")
        print(f"Least effort: {lowest_effort:g} staff-months, tied by IDs {cheapest}.")
        print(f"Equal-weight pick: ID {label(front[0])}, using the average percentile rank")
        print("of size, effort and defects. Compare projects near your planned size below.")
    print("KLOC means thousands of lines of code.")
    print(f"{'Project ID':<20}{'KLOC':>10}{'Staff-months':>16}{'Recorded defects':>20}")
    for i in front:
        row = projects[i]
        print(f"{label(i):<20}{row['Kloc+']:>10,.1f}{row['Effort-']:>16,.1f}"
              f"{row['Defects-']:>20,.0f}")

    print("\n2. Four project types for early budgeting")
    distances, varying_inputs = driver_distances(projects, inputs)
    print("Groups use project driver ratings, with equal weight per varying rating.")
    print("Use the historical staff-month median as a starting point and the middle half as a planning range.")
    print("Read historical effort alongside delivered size.")
    for medoid, members in cluster_projects(distances, 4):
        traits = describe_group(projects, members, varying_inputs)
        name = " / ".join(trait[2] for trait in traits[:2]).capitalize()
        print(f"\n{name} ({len(members)} projects, representative ID {label(medoid)})")
        print("  Common ratings — " + ", ".join(
            f"{phrase} ({count}/{total})" for _, _, phrase, count, total in traits))
        for heading, column in (("Budget in staff-months", "Effort-"),
                                ("Delivered KLOC", "Kloc+"), ("Recorded defects", "Defects-")):
            print(f"  {heading} — {budget_summary(projects, members, column)}")
        print("  Project IDs — " + ", ".join(label(i) for i in sorted(members)))


if __name__ == "__main__":
    main()
