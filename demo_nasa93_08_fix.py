"""Use historical NASA projects to screen changes to a fixed-scope plan."""

import csv
from itertools import combinations, product
from math import log
from pathlib import Path
from statistics import median, quantiles

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
RATINGS = dict(zip(("vl", "l", "n", "h", "vh", "xh"),
                   ("very low", "low", "nominal", "high", "very high", "extra high")))
LEVERS = {
    "pmat": "process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
}
LEVEL = {rating: index for index, rating in enumerate(RATINGS)}


def load():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        inputs = [name for name in reader.fieldnames if not name.endswith(("+", "-", "X"))]
        projects = []
        for line, raw in enumerate(reader, start=2):
            row = {}
            for name in inputs + [SIZE, EFFORT, DEFECTS]:
                value = raw[name].strip()
                row[name] = (None if value in {"", "?"}
                             else float(value) if name[0].isupper() else value)
            if row[SIZE] and row[SIZE] > 0 and all(
                row[outcome] is not None for outcome in (EFFORT, DEFECTS)
            ):
                projects.append((line, row))
    return projects, inputs


def gap(left, right, scales):
    differences = []
    for name, scale in scales.items():
        a, b = left[name], right[name]
        if a is None or b is None:
            differences.append(1)
        elif name[0].isupper():
            differences.append(abs(a - b) / scale if scale else 0)
        else:
            differences.append(a != b)
    return sum(differences) / len(differences)


def scaled(row, outcome, size):
    return row[outcome] * size / row[SIZE]


def estimate(profile, peers, scales, edits):
    # Require three real analogues with the proposed ratings together.
    eligible = [row for row in peers if all(row[name] == value for name, value in edits)]
    if len(eligible) < 3:
        return None
    nearest = sorted(
        eligible,
        key=lambda row: (gap(profile, row, scales), abs(log(row[SIZE] / profile[SIZE]))),
    )[:3]
    return tuple(median(scaled(row, outcome, profile[SIZE]) for row in nearest)
                 for outcome in (EFFORT, DEFECTS))


def options(profile, peers, scales):
    upgrades = {}
    for name in LEVERS:
        current = profile[name]
        if current not in LEVEL:
            continue
        upgrades[name] = sorted({row[name] for row in peers
                                 if LEVEL.get(row[name], -1) > LEVEL[current]})
    for count in (1, 2):
        for names in combinations(upgrades, count):
            for values in product(*(upgrades[name] for name in names)):
                edits = tuple(zip(names, values))
                prediction = estimate({**profile, **dict(edits)}, peers, scales, edits)
                if prediction is not None:
                    steps = sum(LEVEL[value] - LEVEL[profile[name]] for name, value in edits)
                    yield edits, steps, prediction


def cases(projects, inputs):
    for line, profile in projects:
        size = profile[SIZE]
        peers = [row for other, row in projects
                 if other != line and size / 2 <= row[SIZE] <= size * 2
                 and row["rely"] == profile["rely"]]
        if len(peers) < 6:
            continue
        scales = {}
        for name in inputs:
            observed = {row[name] for row in peers if row[name] is not None}
            if len(observed) > 1:
                scales[name] = max(observed) - min(observed) if name[0].isupper() else None
        if not scales:
            continue
        budget = median(scaled(row, EFFORT, size) for row in peers)
        best = quantiles([scaled(row, DEFECTS, size) for row in peers],
                         n=4, method="inclusive")[0]
        baseline = estimate(profile, peers, scales, ())
        yield line, profile, peers, scales, budget, best, baseline


def answer(candidates, quality):
    if quality:
        print("\n2. Cheapest change to match the best teams on defects")
        metric, index, target_index, unit = DEFECTS, 1, 5, "recorded defects"
    else:
        print("\n1. Smallest change to bring a proposal within budget")
        metric, index, target_index, unit = EFFORT, 0, 4, "staff-months"

    flagged = [case for case in candidates
               if case[-1][index] > case[target_index] and case[1][metric] > case[target_index]]
    if not flagged:
        print("  No example exceeded the target in both the historical record and the estimate.")
        return

    ranked = sorted(flagged, reverse=True,
                    key=lambda item: item[-1][index] / max(item[target_index], 1e-9))
    for case in ranked:
        line, profile, peers, scales, budget, best, baseline = case
        feasible = [
            (edits, steps, predicted)
            for edits, steps, predicted in options(profile, peers, scales)
            if (predicted[1] <= best if quality
                else predicted[0] <= budget and predicted[1] <= baseline[1])
        ]
        if feasible:
            break
    else:
        print("  No supported change to one or two ratings meets the target constraints.")
        return

    target = case[target_index]
    print(f"  Example from CSV line {line}, at {profile[SIZE]:g} thousand lines of code.")
    print(f"  Estimated today at {baseline[index]:,.1f} {unit}. Target is {target:,.1f}.")
    if quality:
        print(f"  The defect target is the lower quartile of {len(peers)} comparable projects.")
        print(f"  Current effort is estimated at {baseline[0]:,.1f} staff-months.")
    else:
        print(f"  The assumed budget is the median effort of {len(peers)} comparable projects.")
        print(f"  The change must also keep defects at or below the current estimate "
              f"of {baseline[1]:,.1f}.")

    edits, steps, predicted = min(
        feasible,
        key=lambda option: (
            (option[1], len(option[0])) if quality else (len(option[0]), option[1]),
            option[2][index],
        ),
    )
    for name, value in edits:
        print(f"  Raise {LEVERS[name]} from {RATINGS[profile[name]]} to {RATINGS[value]}.")
    print(f"  With that change: {predicted[0]:,.1f} staff-months and "
          f"{predicted[1]:,.1f} recorded defects. Total rating steps: {steps}.")


def main():
    projects, inputs = load()
    print("NASA software planning examples")
    print("No live proposal, team profile or budget was supplied. These examples use")
    print("the historical projects with the largest estimated relative gaps among those")
    print("for which the search found a change that meets the target.")
    print("Peers have the same required reliability and between half and twice the code size.")
    print("Each estimate uses the median of three projects with the closest recorded")
    print("profiles, scaling their effort and defect counts to the example's fixed code size.")
    print("The search tries one or two rating upgrades. For budget, it changes as few")
    print("ratings as possible. For defects, it minimizes total rating steps, a proxy")
    print("for cost because the CSV has no prices for making these changes.")
    candidates = list(cases(projects, inputs))
    answer(candidates, quality=False)
    answer(candidates, quality=True)
    print("\nThe estimates reflect historical associations. Validate the proposed change")
    print("and its implementation cost before committing a budget.")


if __name__ == "__main__":
    main()
