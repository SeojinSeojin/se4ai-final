"""Find small, historically observed changes for two illustrative NASA93 cases."""

import csv
from itertools import combinations
from math import log2
from pathlib import Path
from statistics import median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
LEVERS = {
    "pmat": "process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
}
RATINGS = dict(zip(("vl", "l", "n", "h", "vh", "xh"),
                   ("very low", "low", "nominal", "high", "very high", "extra high")))
LEVEL = {rating: index for index, rating in enumerate(RATINGS)}


def load():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        fields = [name for name in reader.fieldnames if not name.endswith("X")]
        drivers = [name for name in fields if not name.endswith(("+", "-"))]
        projects = []
        for record in reader:
            row = {}
            for name in fields:
                value = record[name].strip()
                row[name] = (None if value in ("", "?") else
                             float(value) if name[0].isupper() else value)
            projects.append((record["idX"].strip(), row))
    return projects, drivers


def local_projects(reference, target, drivers):
    """Compare similar sizes and recorded project constraints."""
    available = [(key, row) for key, row in reference
                 if row[SIZE] and row[EFFORT] is not None and row[DEFECTS] is not None]

    def distance(project):
        _, row = project
        mismatches = sum(target[name] is None or row[name] != target[name]
                         for name in drivers if name not in LEVERS)
        return mismatches + abs(log2(row[SIZE] / target[SIZE]))

    return sorted(available, key=distance)[:24]


def plan(reference, target, drivers, goal):
    peers = local_projects(reference, target, drivers)
    rates = [row[goal] / row[SIZE] for _, row in peers]
    limit = (median(rates) if goal == EFFORT else
             quantiles(rates, n=4, method="inclusive")[0]) * target[SIZE]

    def estimate(profile):
        def distance(project):
            _, row = project
            return (sum(profile[name] is None or row[name] != profile[name]
                        for name in drivers) + abs(log2(row[SIZE] / target[SIZE])))

        analogs = sorted(peers, key=distance)[:5]
        return median(row[goal] / row[SIZE] for _, row in analogs) * target[SIZE]

    baseline = estimate(target)
    options = set()
    for _, donor in peers:
        changes = {}
        for name in LEVERS:
            before, after = target[name], donor[name]
            if before in LEVEL and after in LEVEL and LEVEL[after] > LEVEL[before]:
                changes[name] = after
        # Require the proposed ratings to have occurred together in a peer.
        # Enumerate subsets as well, since a single upgrade may suffice.
        for count in range(1, len(changes) + 1):
            for subset in combinations(changes.items(), count):
                cost = sum(LEVEL[value] - LEVEL[target[name]] for name, value in subset)
                options.add((cost, count, subset))

    feasible = []
    for cost, count, edits in options:
        prediction = estimate({**target, **dict(edits)})
        if prediction <= limit:
            feasible.append((cost, count, prediction, edits))
    best = min(feasible, default=None)
    return baseline, limit, best


def main():
    projects, drivers = load()
    print("NASA93 planning examples based on historical projects")
    print("No live proposal, budget, team record, or change prices were supplied.")
    print("Each estimate uses the median outcome per thousand lines from five")
    print("similar projects, scaled to the example's unchanged size. The example")
    print("itself is held out. One rating step costs one point in this comparison.")
    print("These are historical estimates. Confirm the expected savings and the")
    print("actual cost of making the change before committing.")
    examples = (
        ("1. What is the smallest change that brings the proposal within budget?",
         "57", EFFORT, "staff-months", "median effort rate among 24 peers"),
        ("2. What is the cheapest change that reaches the best teams’ quality?",
         "48", DEFECTS, "defects", "25th-percentile defect rate among 24 peers"),
    )
    for question, example, goal, unit, benchmark in examples:
        print(f"\n{question}")
        index = next(i for i, (key, _) in enumerate(projects) if key == example)
        _, target = projects[index]
        baseline, limit, result = plan(
            projects[:index] + projects[index + 1:], target, drivers, goal)
        print(f"  Example project {example} has {target[SIZE]:g} thousand lines of code.")
        print(f"  Current setup estimate: {baseline:,.1f} {unit}.")
        print(f"  Target: {limit:,.1f} {unit}, based on the {benchmark}.")
        if baseline <= limit:
            print("  The current setup meets the target.")
        elif result is None:
            print("  No historically supported upgrade in the search meets the target.")
        else:
            cost, _, prediction, edits = result
            for name, value in edits:
                print(f"  Raise {LEVERS[name]} from {RATINGS[target[name]]} to {RATINGS[value]}.")
            print(f"  Estimated result: {prediction:,.1f} {unit}, "
                  f"down {baseline - prediction:,.1f}.")
            steps = "step" if cost == 1 else "steps"
            print(f"  Minimum change among the upgrades searched: {cost} rating {steps}.")


if __name__ == "__main__":
    main()
