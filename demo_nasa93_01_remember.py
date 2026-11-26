"""Compare NASA93 outcomes and describe four historical budgeting groups."""

import csv
import math
from collections import Counter
from pathlib import Path
from statistics import median, quantiles


RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}
DRIVERS = {
    "pmat": "process maturity", "rely": "required reliability",
    "data": "database size rating", "cplx": "product complexity",
    "time": "execution-time constraint", "stor": "storage constraint",
    "pvol": "platform volatility", "acap": "analyst capability",
    "pcap": "programmer capability", "apex": "application experience",
    "plex": "platform experience", "ltex": "language and tool experience",
    "tool": "tool support", "sced": "schedule rating",
}


def read_projects():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        columns = reader.fieldnames
        projects = []
        for record in reader:
            project = {}
            for name in columns:
                value = record[name].strip()
                if value == "?":
                    project[name] = None
                elif name[0].isupper() and not name.endswith("X"):
                    project[name] = float(value)
                else:
                    project[name] = value
            projects.append(project)
    return columns, projects


def print_best(projects, goals):
    scored = []
    for project in projects:
        if all(project[name] is not None for name in goals):
            scores = tuple(project[name] if name.endswith("+") else -project[name]
                           for name in goals)
            scored.append((project, scores))
    best = []
    for project, scores in scored:
        if not any(all(a >= b for a, b in zip(other, scores)) and other != scores
                   for _, other in scored):
            best.append(project)

    print("1. Which projects delivered the best trade-offs?")
    print(f"{len(best)} of {len(scored)} comparable projects offer distinct trade-offs.")
    print("Any improvement over one of these projects requires a trade-off on another outcome.")
    if best:
        largest = max(best, key=lambda row: row["Kloc+"])
        cleanest = min(best, key=lambda row: row["Defects-"])
        print(f"Project {largest['idX']} delivered the most code ({largest['Kloc+']:,.1f} KLOC).")
        print(f"Project {cleanest['idX']} had the fewest defects ({cleanest['Defects-']:,.0f})"
              f" and used {cleanest['Effort-']:,.1f} staff-months to deliver"
              f" {cleanest['Kloc+']:,.1f} KLOC.")
    print(f"{'Project':>8} {'Center':>7} {'Year':>6} {'KLOC':>10}"
          f" {'Staff-months':>14} {'Defects':>10}")
    for project in sorted(best, key=lambda row: row["Kloc+"], reverse=True):
        print(f"{project['idX']:>8} {project['centerX']:>7} {project['YearX']:>6}"
              f" {project['Kloc+']:>10,.1f} {project['Effort-']:>14,.1f}"
              f" {project['Defects-']:>10,.0f}")
    if len(scored) < len(projects):
        print(f"{len(projects) - len(scored)} projects had incomplete outcomes.")
    print("KLOC means thousands of lines of code. Center and year help identify projects.")


def distances(projects, drivers):
    sizes = [math.log1p(row["Kloc+"]) if row["Kloc+"] is not None else None
             for row in projects]
    known_sizes = [size for size in sizes if size is not None]
    spread = max(known_sizes) - min(known_sizes) if known_sizes else 0
    matrix = [[0.0] * len(projects) for _ in projects]
    for i, left in enumerate(projects):
        for j in range(i):
            right = projects[j]
            comparable = [name for name in drivers
                          if left[name] is not None and right[name] is not None]
            total = weight = 0.0
            if comparable:
                total = 2 * sum(left[name] != right[name] for name in comparable)
                total /= len(comparable)
                weight = 2.0
            if spread and sizes[i] is not None and sizes[j] is not None:
                total += abs(sizes[i] - sizes[j]) / spread
                weight += 1
            matrix[i][j] = matrix[j][i] = total / weight if weight else 1.0
    return matrix


def group_projects(matrix, count):
    """Choose real projects as group centers, then improve by swapping centers."""
    indices = range(len(matrix))

    def cost(centers):
        return sum(min(row[center] for center in centers) for row in matrix)

    centers = []
    for _ in range(count):
        centers.append(min((i for i in indices if i not in centers),
                           key=lambda i: cost(centers + [i])))
    while True:
        alternatives = (centers[:position] + [candidate] + centers[position + 1:]
                        for position in range(count) for candidate in indices
                        if candidate not in centers)
        best = min(alternatives, key=cost, default=centers)
        if cost(best) >= cost(centers) - 1e-12:
            break
        centers = best
    groups = {center: [] for center in centers}
    for index in indices:
        center = min(centers, key=lambda c: (matrix[index][c], c != index, c))
        groups[center].append(index)
    return list(groups.values())


def historical_range(projects, name):
    values = [row[name] for row in projects if row[name] is not None]
    if not values:
        return "unavailable"
    low, _, high = quantiles(values, n=4, method="inclusive") if len(values) > 1 else values * 3
    return f"{median(values):,.1f} (middle half {low:,.1f}–{high:,.1f})"


def print_groups(projects, drivers):
    groups = group_projects(distances(projects, drivers), 4)
    overall = {name: Counter(row[name] for row in projects if row[name] is not None)
               for name in drivers}
    print("\n2. Four project types for budgeting")
    print("Groups use software size and project ratings. Effort and defects are summarized afterward.")
    print("For each type, the effort median is a starting point and the middle half shows historical spread.")

    def typical_size(group):
        sizes = [projects[i]["Kloc+"] for i in group if projects[i]["Kloc+"] is not None]
        return median(sizes) if sizes else math.inf

    for group in sorted(groups, key=typical_size):
        members = [projects[i] for i in group]
        signals = []
        for name in drivers:
            counts = Counter(row[name] for row in members if row[name] is not None)
            if counts:
                level, count = counts.most_common(1)[0]
                share = count / sum(counts.values())
                lift = share - overall[name][level] / sum(overall[name].values())
                if lift > 0:
                    signals.append((lift, share, name, level))
        signals.sort(reverse=True)
        labels = [f"{RATINGS.get(level, level)} {DRIVERS.get(name, name)}"
                  for _, _, name, level in signals[:2]]
        label = " and ".join(labels).capitalize() if labels else "Mixed project ratings"
        print(f"\n{label} ({len(members)} projects)")
        print(f"  Delivered KLOC    {historical_range(members, 'Kloc+')}")
        print(f"  Staff-months      {historical_range(members, 'Effort-')}")
        print(f"  Defects           {historical_range(members, 'Defects-')}")


def main():
    columns, projects = read_projects()
    goals = [name for name in columns if name.endswith(("+", "-"))]
    drivers = [name for name in columns
               if name[0].islower() and not name.endswith(("X", "+", "-"))
               and len({row[name] for row in projects if row[name] is not None}) > 1]
    print(f"NASA93 software project review ({len(projects)} projects)\n")
    print_best(projects, goals)
    print_groups(projects, drivers)


if __name__ == "__main__":
    main()
