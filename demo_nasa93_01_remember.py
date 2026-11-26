"""Summarize historical NASA software delivery and project types."""
import csv
from collections import Counter
from pathlib import Path
from statistics import median


DRIVER_NAMES = {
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
    "tool": "software tool use",
    "sced": "schedule rating",
}
RATINGS = dict(vl="very low", l="low", n="nominal", h="high",
               vh="very high", xh="extra high")
OUTCOMES = {"Kloc+": "thousand lines of code", "Effort-": "staff-months",
            "Defects-": "defects"}


def read_projects(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        headers = [name.strip() for name in next(reader)]
        projects = []
        for record in reader:
            project = {}
            for name, raw in zip(headers, record):
                value = raw.strip()
                if value == "?":
                    project[name] = None
                else:
                    project[name] = float(value) if name[0].isupper() else value
            projects.append(project)
    return headers, projects


def delivery_summary(projects, goals):
    complete = [i for i, project in enumerate(projects)
                if all(project[goal] is not None for goal in goals)]
    values = {
        i: tuple(projects[i][goal] * (1 if goal.endswith("+") else -1)
                 for goal in goals)
        for i in complete
    }

    def dominates(left, right):
        return left != right and all(a >= b for a, b in zip(left, right))

    frontier = [i for i in complete
                if not any(dominates(other, values[i]) for other in values.values())]

    def rank(i):
        # Count projects beaten on each outcome, giving ties half credit.
        credits = [
            sum((value > other[column]) + 0.5 * (value == other[column])
                for other in values.values())
            for column, value in enumerate(values[i])
        ]
        return min(credits), sum(credits), -i

    def show(label, i):
        project = projects[i]
        outcomes = ", ".join(f"{project[g]:,g} {OUTCOMES[g]}" for g in goals)
        print(f"  {label}Project {project['idX']} (data row {i + 1}) | {outcomes}")

    print("Which projects delivered the best trade-offs?")
    if not frontier:
        print("  No project has all three outcomes recorded.")
        return
    print(f"  {len(frontier)} of {len(complete)} projects with complete outcomes had "
          "no peer that matched or beat them on all three measures "
          "and beat them on at least one.")
    print("  Five balanced picks from that group, ranked by their weakest "
          "standing across size, effort and defects. Average standing breaks ties.")
    for i in sorted(frontier, key=rank, reverse=True)[:5]:
        show("", i)
    print("  Projects at the extremes of that group")
    for column, goal in enumerate(goals):
        best = max(frontier, key=lambda i: (values[i][column], rank(i)))
        label = {"Kloc+": "Most code", "Effort-": "Least effort",
                 "Defects-": "Fewest defects"}[goal]
        show(f"{label} | ", best)
    print("  All qualifying projects, by data row | "
          + ", ".join(str(i + 1) for i in frontier))
    print("  Data rows count from the first project, below the header.")


def distance(left, right, drivers, spans):
    differences = []
    for driver in drivers:
        a, b = left[driver], right[driver]
        if a is None or b is None:
            continue
        if driver in spans:
            differences.append(abs(a - b) / spans[driver])
        else:
            differences.append(a != b)
    return sum(differences) / len(differences) if differences else 1.0


def cluster_projects(projects, drivers, count):
    spans = {}
    for name in drivers:
        if name[0].isupper():
            values = [row[name] for row in projects if row[name] is not None]
            spans[name] = max(values) - min(values)
    indices = range(len(projects))
    distances = [
        [distance(left, right, drivers, spans) if i != j else 0.0
         for j, right in enumerate(projects)]
        for i, left in enumerate(projects)
    ]

    def cost(centers):
        return sum(min(distances[i][center] for center in centers) for i in indices)

    # Add actual projects as centers, then improve the fit with single swaps.
    centers = []
    for _ in range(count):
        centers.append(min((i for i in indices if i not in centers),
                           key=lambda i: cost(centers + [i])))

    while True:
        best_cost = cost(centers)
        best_centers = centers
        for slot in range(count):
            for candidate in indices:
                if candidate in centers:
                    continue
                trial = centers[:slot] + [candidate] + centers[slot + 1:]
                trial_cost = cost(trial)
                if trial_cost < best_cost - 1e-12:
                    best_cost, best_centers = trial_cost, trial
        if best_centers is centers:
            break
        centers = best_centers

    groups = {center: [] for center in centers}
    for i in indices:
        center = min(centers, key=lambda c: (distances[i][c], c != i, c))
        groups[center].append(projects[i])
    return list(groups.values())


def group_name(group, projects, drivers):
    signatures = []
    for driver in drivers:
        if driver[0].isupper():
            continue
        counts = Counter(row[driver] for row in group if row[driver] is not None)
        if counts:
            value, count = counts.most_common(1)[0]
            prevalence = sum(row[driver] == value for row in projects) / len(projects)
            label = f"{RATINGS.get(value, value)} {DRIVER_NAMES.get(driver, driver)}"
            signatures.append((count / len(group) - prevalence, label))
    return " / ".join(label.capitalize() for _, label in sorted(signatures, reverse=True)[:2])


def budget_summary(projects, drivers, goals):
    groups = cluster_projects(projects, drivers, count=5)
    row_numbers = {id(project): i for i, project in enumerate(projects, start=1)}

    def typical_effort(group):
        effort = [row["Effort-"] for row in group if row["Effort-"] is not None]
        return median(effort) if effort else float("inf")

    groups.sort(key=typical_effort)
    print("\nFive project types for budgeting")
    print("  Projects are grouped by their recorded cost-driver ratings. "
          "Each varying driver gets equal weight.")
    print("  Use the historical median effort as a planning reference and "
          "the observed range to see how widely past projects varied.")
    for group in groups:
        print(f"\n  {group_name(group, projects, drivers)} ({len(group)} projects)")
        for goal in goals:
            values = [row[goal] for row in group if row[goal] is not None]
            summary = (f"{median(values):,g} median, "
                       f"{min(values):,g} to {max(values):,g} observed"
                       if values else "no recorded values")
            print(f"    {OUTCOMES[goal].capitalize()} | {summary}")
        print("    Member data rows | "
              + ", ".join(str(row_numbers[id(row)]) for row in group))


def main():
    headers, projects = read_projects(Path(__file__).with_name("data") / "nasa93dem.csv")
    goals = [name for name in headers if name.endswith(("+", "-"))]
    drivers = [name for name in headers if not name.endswith(("+", "-", "X"))
               and len({row[name] for row in projects if row[name] is not None}) > 1]
    print(f"NASA software delivery history | {len(projects)} projects\n")
    delivery_summary(projects, goals)
    budget_summary(projects, drivers, goals)


if __name__ == "__main__":
    main()
