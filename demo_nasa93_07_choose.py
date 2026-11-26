"""Choose NASA93 setups using a limited number of historical outcome lookups."""

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SETUP_FIELDS = {
    "team": "team cohesion",
    "pmat": "process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "tool": "software tool support",
}
RATINGS = dict(zip(("vl", "l", "n", "h", "vh", "xh"),
                   ("very low", "low", "nominal", "high", "very high", "extra high")))
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"


def value(name, raw):
    raw = raw.strip()
    if raw in {"?", ""}:
        return None
    return float(raw) if name[0].isupper() else raw


def describe(setup):
    return ", ".join(
        f"{RATINGS.get(rating, rating)} {label}"
        for label, rating in zip(SETUP_FIELDS.values(), setup)
    )


def outcome(index, rows, goals, cache):
    # Unselected outcomes stay as raw CSV strings and never enter a decision.
    if index not in cache:
        cache[index] = {name: value(name, rows[index][name]) for name in goals}
    return cache[index]


def general_choice(groups, lookup, goals, rng):
    summaries = []
    for setup, indices in groups.items():
        # Compare setups with repeat evidence and cap the work at two lookups each.
        if len(indices) < 2:
            continue
        results = [lookup(index) for index in rng.sample(indices, 2)]
        if all(row[name] is not None for row in results for name in goals):
            summaries.append((setup, {name: median(row[name] for row in results)
                                      for name in goals}))
    if not summaries:
        return None

    bounds = {
        name: (min(row[name] for _, row in summaries), max(row[name] for _, row in summaries))
        for name in goals
    }

    def score(summary):
        _, row = summary
        gaps = []
        for name, (low, high) in bounds.items():
            if high > low:
                target = high if name.endswith("+") else low
                gaps.append(abs(row[name] - target) / (high - low))
        # Minimize the largest relative shortfall, then the sum of shortfalls.
        return max(gaps, default=0), sum(gaps)

    return min(summaries, key=score)


def flight_choice(groups, lookup, size, budget):
    estimates = []
    for setup, indices in groups.items():
        outcomes = [lookup(index) for index in indices]
        usable = [row for row in outcomes
                  if row[SIZE] and row[EFFORT] is not None and row[DEFECTS] is not None]
        if usable:
            effort = size * median(row[EFFORT] / row[SIZE] for row in usable)
            defects = size * median(row[DEFECTS] / row[SIZE] for row in usable)
            estimates.append((setup, effort, defects, len(usable)))

    if not estimates:
        print("No usable very-high-reliability records were available.")
        return
    if budget is None:
        budget = median(estimate[1] for estimate in estimates)
        budget_basis = "the median projected effort across candidate setups"
    else:
        budget_basis = "the supplied cap"
    print(f"Planning case: {size:g} thousand lines of code, with a cap of "
          f"{budget:,.1f} staff-months ({budget_basis}).")
    eligible = [estimate for estimate in estimates if estimate[1] <= budget]
    if not eligible:
        print("No candidate setup fits the cap.")
        return
    setup, effort, defects, count = min(eligible, key=lambda item: (item[2], item[1], -item[3]))
    print(f"Choose {describe(setup)}.")
    print(f"Projected effort is {effort:,.1f} staff-months with about {defects:,.0f} defects, "
          f"based on {count} comparable historical {'project' if count == 1 else 'projects'}.")
    if count == 1:
        print("The leading estimate rests on one project and needs independent validation.")
    print("Flight comparison uses very high or extra high required reliability as a proxy. "
          "Projections scale historical effort and defects per thousand lines to the planning size.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kloc", type=float, default=50, help="flight project size in thousands of lines")
    parser.add_argument("--budget", type=float, help="flight budget cap in staff-months")
    args = parser.parse_args()
    if not args.kloc > 0 or (args.budget is not None and not args.budget > 0):
        parser.error("project size and budget must be positive")

    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        goals = tuple(name for name in reader.fieldnames if name.endswith(("+", "-")))
        rows = list(reader)

    groups = defaultdict(list)
    flight_groups = defaultdict(list)
    for index, row in enumerate(rows):
        setup = tuple(value(name, row[name]) for name in SETUP_FIELDS)
        if None in setup:
            continue
        groups[setup].append(index)
        if value("rely", row["rely"]) in {"vh", "xh"}:
            flight_groups[setup].append(index)

    cache = {}

    def lookup(index):
        return outcome(index, rows, goals, cache)

    print("1. Best overall team and process setup")
    winner = general_choice(groups, lookup, goals, random.Random(42))
    if winner:
        setup, results = winner
        print(f"Choose {describe(setup)}.")
        print(f"The two sampled projects had a median size of {results[SIZE]:,.1f} thousand lines, "
              f"effort of {results[EFFORT]:,.1f} staff-months, and {results[DEFECTS]:,.0f} defects.")
        print("The comparison balances larger delivered size, lower effort, and fewer defects. "
              "It limits the worst shortfall across the three goals, each scaled to the sampled range.")
    else:
        print("There was too little complete outcome evidence to compare setups.")
    general_count = len(cache)
    print(f"General comparison used {general_count} project outcomes, two per sampled setup.")

    print("\n2. Fewest defects for a flight project within budget")
    flight_choice(flight_groups, lookup, args.kloc, args.budget)
    print(f"Both decisions used {len(cache)} of {len(rows)} historical project outcomes "
          f"({len(cache) - general_count} additional lookups for the flight comparison).")
    print("These are historical comparisons. Team cohesion was rated very high throughout the archive.")


if __name__ == "__main__":
    main()
