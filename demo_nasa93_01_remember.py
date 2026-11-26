"""Summarize the NASA93 archive for software budget reviews."""

import csv
from pathlib import Path
from statistics import median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
GROUP_COUNT = 5
DRIVER_NAMES = {
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size",
    "cplx": "product complexity",
    "time": "execution-time constraint",
    "stor": "memory constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language/tool experience",
    "tool": "software tool use",
    "sced": "required schedule",
}
RATINGS = dict(vl="very low", l="low", n="nominal", h="high", vh="very high", xh="extra high")


def read_archive():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        names = [name.strip() for name in next(reader)]
        projects = []
        for record in reader:
            project = {}
            for name, cell in zip(names, record):
                value = cell.strip()
                if not value or value == "?":
                    project[name] = None
                else:
                    project[name] = float(value) if name[0].isupper() else value
            projects.append(project)
    return names, projects


def outcome_ranks(projects, goals):
    complete = [i for i, project in enumerate(projects)
                if all(project[goal] is not None for goal in goals)]
    ranks = {i: [] for i in complete}
    for goal in goals:
        direction = -1 if goal.endswith("+") else 1
        values = [direction * projects[i][goal] for i in complete]
        for i in complete:
            value = direction * projects[i][goal]
            ranks[i].append(sum(other < value for other in values) / max(1, len(values) - 1))
    return ranks


def dominates(left, right):
    return left != right and all(a <= b for a, b in zip(left, right))


def driver_distances(projects, drivers):
    columns = []
    for driver in drivers:
        values = [project[driver] for project in projects]
        observed = {value for value in values if value is not None}
        if len(observed) > 1:
            span = max(observed) - min(observed) if driver[0].isupper() else None
            columns.append((values, span))

    def distance(i, j):
        differences = []
        for values, span in columns:
            left, right = values[i], values[j]
            if left is not None and right is not None:
                differences.append(abs(left - right) / span if span else float(left != right))
        return sum(differences) / len(differences) if differences else 1.0

    return [[distance(i, j) if i != j else 0.0 for j in range(len(projects))]
            for i in range(len(projects))]


def group_by_drivers(distances, count):
    """Use actual projects as representatives, improving them by swaps."""
    candidates = range(len(distances))

    def cost(medoids):
        return sum(min(row[medoid] for medoid in medoids) for row in distances)

    medoids = []
    for _ in range(count):
        medoids.append(min((i for i in candidates if i not in medoids),
                           key=lambda i: cost([*medoids, i])))
    while True:
        swaps = ([*medoids[:slot], candidate, *medoids[slot + 1:]]
                 for candidate in candidates if candidate not in medoids
                 for slot in range(count))
        best = min(swaps, key=cost, default=medoids)
        if cost(best) >= cost(medoids) - 1e-12:
            break
        medoids = best

    groups = {medoid: [] for medoid in medoids}
    for i in candidates:
        closest = min(medoids, key=lambda medoid: (distances[i][medoid], medoid != i, medoid))
        groups[closest].append(i)
    return groups


def group_label(projects, members, drivers):
    # Pick common ratings that stand out against the archive as a whole.
    signals = []
    for driver in drivers:
        if driver not in DRIVER_NAMES:
            continue
        known = [project[driver] for project in projects if project[driver] is not None]
        local = [projects[i][driver] for i in members if projects[i][driver] is not None]
        if local:
            rating = max(sorted(set(local)), key=local.count)
            share = local.count(rating) / len(local)
            lift = share - known.count(rating) / len(known)
            signals.append((lift, share, driver, rating))
    descriptions = [
        f"{RATINGS.get(rating, rating)} {DRIVER_NAMES[driver]}"
        for _, _, driver, rating in sorted(signals, reverse=True)[:2]
    ]
    return " / ".join(descriptions).capitalize()


def display(value):
    return "unavailable" if value is None else f"{value:,.1f}".removesuffix(".0")


def main():
    names, projects = read_archive()
    goals = [name for name in names if name.endswith(("+", "-"))]
    drivers = [name for name in names if not name.endswith(("+", "-", "X"))]
    ranks = outcome_ranks(projects, goals)
    ids = [project["idX"] for project in projects]

    def project_id(i):
        identifier = ids[i]
        if identifier is None:
            return f"record {i + 1}"
        suffix = f" (record {i + 1})" if ids.count(identifier) > 1 else ""
        return f"{identifier}{suffix}"

    def outcomes(project):
        return " | ".join(display(project[name]) for name in ("Kloc+", "Effort-", "Defects-"))

    print(f"NASA93 budget review | {len(projects)} historical projects")
    print("\n1. Which projects delivered the most software for the least effort and fewest defects?")
    print("Each project listed has a trade-off worth considering: improving one outcome")
    print("requires giving up ground on another. The list uses equal weight for the")
    print("relative standing on software size, effort and defects.")
    if len(ranks) < len(projects):
        print(f"Projects with missing outcomes excluded from ranking: {len(projects) - len(ranks)}")
    ordered = sorted(ranks, key=lambda i: (sum(ranks[i]), i))
    frontier = [i for i in ordered if not any(dominates(other, ranks[i]) for other in ranks.values())]
    if frontier:
        top = frontier[0]
        largest = max(frontier, key=lambda i: projects[i]["Kloc+"])
        print(f"Best equal-weight trade-off: project {project_id(top)} "
              f"({display(projects[top]['Kloc+'])} thousand lines, "
              f"{display(projects[top]['Effort-'])} staff-months, "
              f"{display(projects[top]['Defects-'])} defects).")
        print(f"Largest delivery: project {project_id(largest)}. "
              f"See its effort and defect trade-off below.")
    print(f"\n{len(frontier)} projects on the trade-off list")
    print("Project ID | Thousand lines of code | Staff-months | Recorded defects")
    for i in frontier:
        print(f"{project_id(i)} | {outcomes(projects[i])}")

    print("\n2. What project types can we budget for differently?")
    print("Five groups based on project ratings such as complexity, platform constraints,")
    print("and team experience. Compare new work with the closest group and use its")
    print("effort median and middle-half range as historical reference points.")
    print("Effort ranges overlap, so also check the planned software size.")
    groups = group_by_drivers(driver_distances(projects, drivers), min(GROUP_COUNT, len(projects)))

    def observed(members, name):
        return [projects[i][name] for i in members if projects[i][name] is not None]

    def effort_key(members):
        efforts = observed(members, "Effort-")
        return median(efforts) if efforts else float("inf")

    for medoid, members in sorted(groups.items(), key=lambda item: effort_key(item[1])):
        efforts = observed(members, "Effort-")
        medians = {
            name: median(values) if (values := observed(members, name)) else None
            for name in goals
        }
        print(f"\n{group_label(projects, members, drivers)} ({len(members)} projects)")
        print(f"  Historical medians (thousand lines | staff-months | defects): {outcomes(medians)}")
        if len(efforts) >= 2:
            lower, _, upper = quantiles(efforts, method="inclusive")
            print(f"  Middle half of effort: {display(lower)}–{display(upper)} staff-months")
        if efforts:
            print(f"  Observed effort range: {display(min(efforts))}–{display(max(efforts))} staff-months")
        print(f"  Representative project: {project_id(medoid)}")
        print("  Project IDs: " + ", ".join(project_id(i) for i in members))


if __name__ == "__main__":
    main()
