"""Summarize historical software trade-offs and budget reference groups."""

import csv
from collections import Counter
from math import log1p
from pathlib import Path
from statistics import median, quantiles

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
DRIVER_NAMES = {
    "pmat": "process maturity", "rely": "required reliability",
    "data": "database size", "cplx": "product complexity",
    "time": "execution-time constraint", "stor": "storage constraint",
    "pvol": "platform volatility", "acap": "analyst capability",
    "pcap": "programmer capability", "apex": "application experience",
    "plex": "platform experience", "ltex": "language and tool experience",
    "tool": "use of software tools", "sced": "schedule rating",
}
RATING = dict(vl="very low", l="low", n="nominal", h="high",
              vh="very high", xh="extra high")


def read_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        columns = reader.fieldnames
        projects = []
        for raw in reader:
            project = {}
            for column in columns:
                value = raw[column].strip()
                project[column] = (
                    None if value == "?" else
                    float(value) if column[0].isupper() and not column.endswith("X")
                    else value
                )
            projects.append(project)
    return projects, columns


def label_projects(projects):
    counts = Counter(project["idX"] for project in projects)
    return [
        f"{project['idX']} (record {record})"
        if counts[project["idX"]] > 1 or project["idX"] is None
        else project["idX"]
        for record, project in enumerate(projects, 1)
    ]


def scaled(values):
    present = [value for value in values if value is not None]
    low, high = min(present), max(present)
    return [None if value is None else (value - low) / (high - low or 1)
            for value in values]


def show_tradeoffs(projects, labels, goals):
    complete = [i for i, project in enumerate(projects)
                if all(project[goal] is not None for goal in goals)]
    outcomes = {i: tuple(projects[i][goal] for goal in goals) for i in complete}
    direction = [-1 if goal.endswith("+") else 1 for goal in goals]
    losses = {i: tuple(value * sign for value, sign in zip(row, direction))
              for i, row in outcomes.items()}
    frontier = [i for i in complete if not any(
        other != losses[i] and all(a <= b for a, b in zip(other, losses[i]))
        for other in losses.values()
    )]

    def table(indices):
        print(f"{'Project':<21} {'KLOC':>8} {'Staff-months':>13} {'Defects':>9}")
        for i in indices:
            size, effort, defects = (projects[i][key]
                                     for key in ("Kloc+", "Effort-", "Defects-"))
            print(f"{labels[i]:<21} {size:8,.1f} {effort:13,.1f} {defects:9,.0f}")

    print("1. Which projects delivered the best trade-offs?")
    print("KLOC means thousands of lines of code. More code, fewer staff-months,")
    print("and fewer recorded defects are the three goals.")
    if len(complete) < len(projects):
        print(f"Excluded {len(projects) - len(complete)} projects with missing outcomes.")
    for goal, title, unit in (("Kloc+", "Most software", "KLOC"),
                              ("Effort-", "Least effort", "staff-months"),
                              ("Defects-", "Fewest defects", "defects")):
        best = (max if goal.endswith("+") else min)(projects[i][goal] for i in complete)
        print(f"  {title} — "
              + ", ".join(labels[i] for i in complete if projects[i][goal] == best)
              + f" ({best:,g} {unit}).")
    print(f"\n{len(frontier)} of {len(complete)} projects are on the trade-off frontier.")
    print("Each has no peer that matches or beats it on all three goals and beats")
    print("it on at least one.")

    shortfalls = []
    for goal in goals:
        normalized = scaled([log1p(projects[i][goal]) for i in complete])
        shortfalls.append(dict(zip(complete, (
            1 - value if goal.endswith("+") else value for value in normalized
        ))))
    shortlist = sorted(frontier, key=lambda i: sum(d[i] ** 2 for d in shortfalls))[:5]
    print("\nFive balanced choices, with equal weight on the three goals after")
    print("log scaling to compare proportional differences across their observed ranges.")
    table(shortlist)
    print("\nAll frontier project IDs")
    print("  " + ", ".join(labels[i] for i in frontier))


def project_distances(projects, columns):
    drivers = [key for key in columns if not key[0].isupper()
               and not key.endswith(("X", "+", "-"))
               and len({row[key] for row in projects if row[key] is not None}) > 1]
    sizes = scaled([log1p(row["Kloc+"]) if row["Kloc+"] is not None else None
                    for row in projects])

    def distance(i, j):
        if i == j:
            return 0
        a, b = projects[i], projects[j]
        mismatches = [a[key] != b[key] for key in drivers
                      if a[key] is not None and b[key] is not None]
        parts = []
        if mismatches:
            parts.append(sum(mismatches) / len(mismatches))
        if sizes[i] is not None and sizes[j] is not None:
            parts.append(abs(sizes[i] - sizes[j]))
        return sum(parts) / len(parts) if parts else 1

    return [[distance(i, j) for j in range(len(projects))]
            for i in range(len(projects))], drivers


def group_projects(distances, count):
    """Choose actual projects as centers by minimizing distance to the nearest."""
    indices = range(len(distances))

    def cost(centers):
        return sum(min(row[j] for j in centers) for row in distances)

    centers = []
    while len(centers) < count:
        centers.append(min((i for i in indices if i not in centers),
                           key=lambda i: cost(centers + [i])))
    while True:
        best_cost, replacement = min(
            (cost(trial), trial)
            for position in range(count)
            for candidate in indices if candidate not in centers
            for trial in [centers[:position] + [candidate] + centers[position + 1:]]
        )
        if best_cost >= cost(centers) - 1e-12:
            break
        centers = replacement
    groups = {center: [] for center in centers}
    for i in indices:
        center = min(centers, key=lambda j: (distances[i][j], j != i, j))
        groups[center].append(i)
    return groups


def show_budget_groups(projects, labels, columns):
    distances, drivers = project_distances(projects, columns)
    groups = group_projects(distances, 4)

    def values(members, key):
        return [projects[i][key] for i in members if projects[i][key] is not None]

    print("\n2. Four project types for budget comparisons")
    print("Groups use software size and project ratings with equal weight on size and")
    print("the ratings together. Effort and defects are held back for the summaries.")
    print("Match a new project on expected size and ratings. Use the historical")
    print("median as a starting point and the middle half of effort as a reference range.")
    by_size = sorted(groups.items(), key=lambda pair: median(values(pair[1], "Kloc+")))
    overall = {key: Counter(values(range(len(projects)), key)) for key in drivers}
    for size_name, (center, members) in zip(
        ("Smallest", "Smaller mid-sized", "Larger mid-sized", "Largest"), by_size
    ):
        profile = []
        for key in drivers:
            counts = Counter(values(members, key))
            if counts:
                rating, frequency = counts.most_common(1)[0]
                share = frequency / counts.total()
                lift = share - overall[key][rating] / overall[key].total()
                profile.append((lift, key, rating, share))
        profile.sort(reverse=True)
        _, key, rating, _ = profile[0]
        typical = median(values(members, "Kloc+"))
        efforts = values(members, "Effort-")
        lower, _, upper = quantiles(efforts, n=4, method="inclusive")
        bugs = median(values(members, "Defects-"))
        print(f"\n{size_name} projects / {RATING.get(rating, rating)} "
              f"{DRIVER_NAMES.get(key, key)} ({len(members)} projects)")
        print(f"  Typical size {typical:,.1f} KLOC. Median effort {median(efforts):,.1f} "
              f"staff-months.")
        print(f"  Middle half of effort {lower:,.1f}–{upper:,.1f} staff-months. "
              f"Median defects {bugs:,.1f}.")
        print("  Common ratings that distinguish this group")
        for _, key, rating, share in profile[:2]:
            print(f"    {DRIVER_NAMES.get(key, key).capitalize()} — "
                  f"{RATING.get(rating, rating)} in {share:.0%} of rated projects.")
        print(f"  Representative project {labels[center]}.")
        print("  Project IDs " + ", ".join(labels[i] for i in members))


def main():
    projects, columns = read_projects()
    labels = label_projects(projects)
    goals = [column for column in columns if column.endswith(("+", "-"))]
    print(f"NASA software project history | {len(projects)} projects\n")
    show_tradeoffs(projects, labels, goals)
    show_budget_groups(projects, labels, columns)


if __name__ == "__main__":
    main()
