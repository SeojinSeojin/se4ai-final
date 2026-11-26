"""Find small, historically observed changes for two NASA93 planning examples."""

import csv
from math import log
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
ACTIONS = {
    "team": "team cohesion",
    "pmat": "process maturity",
    "tool": "tool support",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high",
}
LEVEL = {rating: level for level, rating in enumerate(RATINGS)}
SIZE_PEERS = 20
MATCHES = 5


def load_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        inputs = [
            name for name in reader.fieldnames if not name.endswith(("X", "+", "-"))
        ]
        projects = []
        for index, raw in enumerate(reader, start=1):
            row = {"archive_row": index}
            for name, value in raw.items():
                if name.endswith("X"):
                    continue
                value = value.strip()
                row[name] = (
                    None if value in {"?", ""}
                    else float(value) if name[0].isupper() else value
                )
            if row[SIZE] and all(row[goal] is not None for goal in (EFFORT, DEFECTS)):
                projects.append(row)
    return inputs, projects


def size_gap(left, right):
    return abs(log(left[SIZE] / right[SIZE]))


def estimate(profile, peers, inputs, ranges):
    def distance(peer):
        gaps = []
        for name in inputs:
            a, b = profile[name], peer[name]
            if a is None or b is None:
                gaps.append(1)
            elif name in ACTIONS and a in LEVEL and b in LEVEL:
                gaps.append(abs(LEVEL[a] - LEVEL[b]) / (len(LEVEL) - 1))
            elif name[0].isupper():
                span = ranges[name]
                gaps.append(abs(a - b) / span if span else 0)
            else:
                gaps.append(float(a != b))
        return sum(gaps) / len(gaps), size_gap(profile, peer), peer["archive_row"]

    matches = sorted(peers, key=distance)[:MATCHES]
    return tuple(
        profile[SIZE] * median(peer[goal] / peer[SIZE] for peer in matches)
        for goal in (EFFORT, DEFECTS)
    )


def action_values(row):
    return tuple(row[name] for name in ACTIONS)


def evaluate(project, peers, inputs, ranges, metric):
    baseline = estimate(project, peers, inputs, ranges)
    rates = sorted(peer[(EFFORT, DEFECTS)[metric]] / peer[SIZE] for peer in peers)
    if metric == 0:
        target = median(rates) * project[SIZE]
    else:
        target = rates[(len(rates) - 1) // 4] * project[SIZE]
    if metric == 1:
        typical_defects = median(rates) * project[SIZE]
        if min(project[DEFECTS], baseline[1]) <= typical_defects:
            return None
    if baseline[metric] <= target:
        return None

    original = action_values(project)
    options = []
    for ratings in sorted({action_values(peer) for peer in peers}):
        if not all(rating in LEVEL for rating in ratings) or ratings == original:
            continue
        steps = [LEVEL[new] - LEVEL[old] for old, new in zip(original, ratings)]
        if min(steps) < 0:
            continue
        revised = dict(project, **dict(zip(ACTIONS, ratings)))
        forecast = estimate(revised, peers, inputs, ranges)
        if forecast[metric] <= target:
            changed = sum(step > 0 for step in steps)
            if metric == 0:
                rank = (changed, sum(steps), forecast[0], ratings)
            else:
                rank = (forecast[0], sum(steps), changed, ratings)
            options.append((rank, ratings, forecast))

    if options:
        _, ratings, forecast = min(options)
        return baseline, target, ratings, forecast
    return None


def report(projects, inputs, ranges, metric):
    if metric == 0:
        print("\n1. What is the smallest change that would bring the proposal within budget?")
        print("   Example budget: the median labor per thousand lines among similarly sized projects.")
    else:
        print("\n2. What is the cheapest change that would bring defects in line with the best teams?")
        print("   Quality target: the low-defect quarter of similarly sized projects, per thousand lines.")

    for project in projects:
        if not all(rating in LEVEL for rating in action_values(project)):
            continue
        peers = sorted(
            (peer for peer in projects if peer is not project),
            key=lambda peer: (size_gap(project, peer), peer["archive_row"]),
        )[:SIZE_PEERS]
        if len(peers) < MATCHES:
            break
        result = evaluate(project, peers, inputs, ranges, metric)
        if result is None:
            continue
        baseline, target, ratings, forecast = result
        print(f"   Example project {project['archive_row']} has {project[SIZE]:g} thousand lines of code.")
        for (name, label), new in zip(ACTIONS.items(), ratings):
            if project[name] != new:
                print(f"   Raise {label} from {RATINGS[project[name]]} to {RATINGS[new]}.")
        if metric == 0:
            print(f"   Estimated labor drops from {baseline[0]:,.1f} to {forecast[0]:,.1f}"
                  f" staff-months against a {target:,.1f} staff-month cap.")
        else:
            print(f"   The archive recorded {project[DEFECTS]:,.0f} defects for this project.")
            print(f"   Estimated defects drop from {baseline[1]:,.1f} to {forecast[1]:,.1f}"
                  f" against a target of {target:,.1f}.")
            print(f"   Estimated project labor moves from {baseline[0]:,.1f} to"
                  f" {forecast[0]:,.1f} staff-months.")
        return
    print("   No observed combination of rating improvements reached this target.")


def main():
    inputs, projects = load_projects()
    ranges = {}
    for name in inputs:
        if name[0].isupper():
            values = [row[name] for row in projects if row[name] is not None]
            ranges[name] = max(values) - min(values) if values else 0

    print("NASA93 planning examples for Morgan")
    print("Each example uses the first archive project whose estimate misses the target")
    print("and has an observed combination of rating improvements that meets it.")
    print("The example project is held out. For each estimate, we take the five closest")
    print("profiles among the 20 closest in code size and scale their median labor and")
    print("defects per thousand lines to the example's size. Code size and other project")
    print("requirements are held fixed when testing changes.")
    print("For budget, smallest means fewest ratings changed, then fewest rating steps.")
    print("For quality, cheapest means lowest estimated project labor, with fewer rating")
    print("steps breaking ties. The archive has no separate prices for making changes.")
    report(projects, inputs, ranges, metric=0)
    report(projects, inputs, ranges, metric=1)
    print("\nThese historical comparisons can help prioritize a change to investigate.")
    print("Confirm implementation costs and validate the expected effects before sign-off.")


if __name__ == "__main__":
    main()
