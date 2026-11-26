"""Compare historical NASA93 outcomes and summarize project types for budgeting."""

import csv
from math import log1p, sqrt
from pathlib import Path
from statistics import median


DRIVER_NAMES = {
    "pmat": "process maturity", "rely": "required reliability",
    "data": "database size rating", "cplx": "product complexity",
    "time": "execution-time constraint", "stor": "storage constraint",
    "pvol": "platform volatility", "acap": "analyst capability",
    "pcap": "programmer capability", "apex": "application experience",
    "plex": "platform experience", "ltex": "language and tool experience",
    "tool": "software tool use", "sced": "schedule rating",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def read_projects():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        headers = reader.fieldnames
        projects = []
        for row in reader:
            project = {}
            for name in headers:
                value = row[name].strip()
                project[name] = (
                    None if value == "?" else float(value) if name[0].isupper() else value
                )
            projects.append(project)
    return headers, projects


def report_outcomes(projects, goals):
    complete = [
        i for i, project in enumerate(projects)
        if all(project[name] is not None for name in goals)
    ]
    # Orient all outcomes so that larger is better.
    outcomes = {
        i: tuple(projects[i][name] * (1 if name.endswith("+") else -1) for name in goals)
        for i in complete
    }

    def dominates(left, right):
        return left != right and all(a >= b for a, b in zip(left, right))

    frontier = [
        i for i in complete
        if not any(dominates(outcomes[j], outcomes[i]) for j in complete)
    ]
    print("\n1. Which projects delivered the best trade-offs?")
    print(f"Among {len(complete)} projects with all three outcomes, {len(frontier)} "
          "had no peer that matched or beat them on all three and beat them on at least one.")
    if not frontier:
        return
    # Log scaling keeps the largest projects from setting almost the entire scale.
    scaled = {
        i: tuple(log1p(projects[i][name]) for name in goals) for i in complete
    }
    bounds = [(min(values), max(values)) for values in zip(*scaled.values())]

    def distance_to_best(i):
        gaps = []
        for value, (low, high), name in zip(scaled[i], bounds, goals):
            gap = high - value if name.endswith("+") else value - low
            gaps.append(gap / (high - low) if high > low else 0)
        return sqrt(sum(gap ** 2 for gap in gaps) / len(gaps))

    ranked = sorted(frontier, key=lambda i: (distance_to_best(i), i))
    shortlisted = ", ".join(projects[i]["idX"] for i in ranked[:3])
    print(f"The strongest balanced choices are projects {shortlisted}, in that order.")
    print("The ranking gives equal weight to size, effort, and defects after log scaling"
          "\nand normalization to 0–1.")
    print("An asterisk marks the top three balanced projects. Row counts begin after the header.")
    print(f"{'Project ID':>12} {'Data row':>9} {'KLOC':>10} {'Staff-months':>14} {'Defects':>10}")
    for rank, i in enumerate(ranked):
        project = projects[i]
        mark = "*" if rank < 3 else " "
        print(f"{project['idX']:>12} {i + 1:>9} {project['Kloc+']:>10,.2f} "
              f"{project['Effort-']:>14,.1f} {project['Defects-']:>10,.0f} {mark}")


def project_distances(projects, drivers):
    ranges = {}
    for name in drivers:
        if name[0].isupper():
            known = [project[name] for project in projects if project[name] is not None]
            ranges[name] = max(known) - min(known)

    def distance(left, right):
        differences = []
        for name in drivers:
            a, b = left[name], right[name]
            if a is None or b is None:
                continue
            differences.append(abs(a - b) / ranges[name] if name in ranges else a != b)
        return sum(differences) / len(differences) if differences else 1.0

    return [
        [distance(left, right) if i != j else 0.0 for j, right in enumerate(projects)]
        for i, left in enumerate(projects)
    ]


def cluster(distances, count):
    """Pick representative projects greedily, then improve them by swaps."""
    indices = range(len(distances))

    def cost(medoids):
        return sum(min(row[m] for m in medoids) for row in distances)

    medoids = []
    for _ in range(count):
        medoids.append(min((i for i in indices if i not in medoids),
                           key=lambda i: cost([*medoids, i])))
    best_cost = cost(medoids)
    while True:
        best_medoids = medoids
        for old in medoids:
            retained = [m for m in medoids if m != old]
            for new in indices:
                if new in medoids:
                    continue
                trial = [*retained, new]
                trial_cost = cost(trial)
                if trial_cost < best_cost - 1e-12:
                    best_medoids, best_cost = trial, trial_cost
        if best_medoids == medoids:
            break
        medoids = best_medoids

    groups = {m: [] for m in sorted(medoids)}
    for i, row in enumerate(distances):
        nearest = i if i in groups else min(groups, key=lambda m: row[m])
        groups[nearest].append(i)
    return groups


def report_types(projects, drivers):
    groups = cluster(project_distances(projects, drivers), 4)
    print("\n2. Four project types for budgeting")
    print("Groups use the project ratings only, with equal weight for each rating that varies.")
    print("Use the historical median effort as a starting point for a similar-sized project")
    print("and the observed range to see how much effort varied within the type. KLOC means")
    print("thousand lines of code. The CSV's Defects field supplies the bug counts.")

    def summary(members, name):
        values = [project[name] for project in members if project[name] is not None]
        if not values:
            return "unavailable"
        return f"{median(values):,.1f} median ({min(values):,.1f}–{max(values):,.1f})"

    for medoid, indices in groups.items():
        members = [projects[i] for i in indices]
        # Describe ratings from the representative project that are unusually common here.
        traits = []
        for name in drivers:
            rating = projects[medoid][name]
            if rating not in RATINGS:
                continue
            share = sum(project[name] == rating for project in members) / len(members)
            baseline = sum(project[name] == rating for project in projects) / len(projects)
            traits.append((share - baseline, name, rating, share))
        traits.sort(reverse=True)
        title = " / ".join(f"{RATINGS[rating].capitalize()} {DRIVER_NAMES.get(name, name)}"
                           for _, name, rating, _ in traits[:2])
        print(f"\n{title} ({len(members)} projects)")
        for _, name, rating, share in traits[:2]:
            print(f"  {DRIVER_NAMES.get(name, name).capitalize()} rated {RATINGS[rating]} "
                  f"in {share:.0%} of this group.")
        for name, label in (("Kloc+", "Size (KLOC)"), ("Effort-", "Effort (staff-months)"),
                            ("Defects-", "Defects")):
            print(f"  {label:<22} {summary(members, name)}")
        print("  Data rows " + ", ".join(str(i + 1) for i in indices))


def main():
    headers, projects = read_projects()
    goals = [name for name in headers if name.endswith(("+", "-"))]
    drivers = [
        name for name in headers
        if not name.endswith(("+", "-", "X"))
        and len({project[name] for project in projects if project[name] is not None}) > 1
    ]
    print(f"NASA93 historical software projects ({len(projects)} records)")
    report_outcomes(projects, goals)
    report_types(projects, drivers)


if __name__ == "__main__":
    main()
