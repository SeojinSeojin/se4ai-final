"""Find small, upgrades supported by historical peers for two NASA93 examples."""

from itertools import product
from math import log
from pathlib import Path
from statistics import median, quantiles

import ezr


RATINGS = ("vl", "l", "n", "h", "vh", "xh")
ACTIONS = {
    "pmat": "Development process maturity",
    "acap": "Analyst capability",
    "pcap": "Programmer capability",
    "apex": "Experience with the application",
    "plex": "Experience with the platform",
    "ltex": "Experience with the language and tools",
    "tool": "Use of software tools",
}
LABELS = dict(zip(RATINGS, (
    "very low", "low", "nominal", "high", "very high", "extra high"
)))


def recommend(table, size, goal, quality):
    editable = [col for col in table.x if col.txt in ACTIONS]
    fixed = [col for col in table.x if col.txt not in ACTIONS]
    rows = [row for row in table.rows
            if row[size] != "?" and row[size] > 0 and row[goal] != "?"]

    def ratings(row):
        return tuple(row[col.at] for col in editable)

    def peers(case):
        def distance(row):
            size_gap = abs(log(row[size] / case[size])) / log(2)
            context_gap = sum(ezr.gap(col, row[col.at], case[col.at])
                              for col in fixed) / len(fixed)
            return size_gap + context_gap

        comparable = [row for row in rows if row is not case
                      and 0.5 <= row[size] / case[size] <= 2]
        return sorted(comparable, key=distance)[:20]

    def estimate(profile, reference):
        def mismatch(row):
            return sum(ezr.gap(col, value, row[col.at])
                       for col, value in zip(editable, profile))

        # Stable sorting breaks ties in favor of closer size and context.
        neighbors = sorted(reference, key=mismatch)[:5]
        return median(row[goal] / row[size] for row in neighbors)

    examples = []
    for case in rows:
        current = ratings(case)
        reference = peers(case)
        if len(reference) < 10 or any(value not in RATINGS for value in current):
            continue
        rates = [row[goal] / row[size] for row in reference]
        target = quantiles(rates, n=4, method="inclusive")[0] if quality else median(rates)
        baseline = estimate(current, reference)
        if baseline > target > 0:
            examples.append((baseline / target, case, reference, baseline, target))

    for _, case, reference, baseline, target in sorted(
            examples, key=lambda example: example[0], reverse=True):
        current = ratings(case)
        options = []
        profiles = set()
        for row in reference:
            # A peer can support any subset of its upgrades to the current ratings.
            choices = [
                (old, new) if new in RATINGS and RATINGS.index(new) > RATINGS.index(old)
                else (old,)
                for old, new in zip(current, ratings(row))
            ]
            profiles.update(product(*choices))

        profiles.discard(current)
        for profile in profiles:
            steps = [RATINGS.index(new) - RATINGS.index(old)
                     for old, new in zip(current, profile)]
            projected = estimate(profile, reference)
            if projected <= target:
                count, cost = sum(step > 0 for step in steps), sum(steps)
                priority = (cost, count) if quality else (count, cost)
                options.append((priority, projected, profile, count, cost))

        if options:
            _, projected, profile, count, cost = min(options)
            return case, len(reference), baseline, target, projected, [
                (ACTIONS[col.txt], LABELS[old], LABELS[new])
                for col, old, new in zip(editable, current, profile)
                if old != new
            ], count, cost
    return None


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    goals = {col.txt: col.at for col in table.y}
    size = goals["Kloc+"]
    project_id = table.names.index("idX")

    print("NASA93 budget and quality review")
    print("No proposal, team, budget cap, or change prices were supplied.")
    print("Each example uses the most over-target forecast with a feasible fix.")
    print("Forecasts use the median outcome per thousand lines from five similar")
    print("projects. Up to 20 peers supply the benchmark and the upgrades to try.")
    print("Project size, requirements, and schedule ratings are held fixed.")
    print("A one-level improvement in any rating counts as one cost unit.")
    print("Historical comparisons suggest what to investigate before committing funds.")

    for title, goal, unit, benchmark, quality in (
        ("Smallest change to meet budget", "Effort-", "staff-months",
         "peer median effort per thousand lines", False),
        ("Cheapest change to reach top-team quality", "Defects-", "defects",
         "best-quarter cutoff for peer defects per thousand lines", True),
    ):
        print(f"\n{title}")
        result = recommend(table, size, goals[goal], quality)
        if result is None:
            print("No peer-supported upgrade met the benchmark in these examples.")
            continue
        case, peers, baseline, target, projected, changes, count, cost = result
        lines = case[size]
        print(f"Example project {case[project_id]} covers {lines:g} thousand lines.")
        print(f"Target is {target * lines:,.1f} {unit} ({benchmark}, {peers} peers).")
        print(f"Forecast moves from {baseline * lines:,.1f} to "
              f"{projected * lines:,.1f} {unit}.")
        for action, old, new in changes:
            print(f"  Raise {action.lower()} from {old} to {new}.")
        ratings = "rating" if count == 1 else "ratings"
        units = "cost unit" if cost == 1 else "cost units"
        print(f"Total change covers {count} {ratings} and {cost} {units}.")
        print(f"Forecast is {(target - projected) * lines:,.1f} {unit} below target.")
        if quality:
            print("This is the lowest rating-step cost among peer-supported options that qualify.")
        else:
            print("This changes the fewest ratings among peer-supported options that qualify.")


if __name__ == "__main__":
    main()
