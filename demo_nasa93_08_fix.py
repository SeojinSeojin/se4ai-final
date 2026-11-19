"""Find small, historically supported changes to two NASA93 planning examples."""

import csv
import math
from itertools import combinations
from pathlib import Path
from statistics import median, quantiles

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
BUDGET = 300
NEIGHBORS = 5
LEVELS = ("vl", "l", "n", "h", "vh", "xh")
RATING_NAMES = dict(zip(LEVELS, (
    "very low", "low", "nominal", "high", "very high", "extra high"
)))
LEVERS = {
    "pmat": "process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "tool support",
}


def read_projects():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        ratings = [
            name for name in reader.fieldnames
            if name[0].islower() and not name.endswith(("X", "+", "-"))
        ]
        projects = []
        for raw in reader:
            row = {}
            for name in (*ratings, SIZE, EFFORT, DEFECTS):
                cell = raw[name].strip()
                row[name] = (None if cell in ("", "?") else
                             float(cell) if name[0].isupper() else cell)
            if (all(row[name] is not None for name in (SIZE, EFFORT, DEFECTS))
                    and row[SIZE] > 0):
                row["id"] = raw["idX"].strip()
                projects.append(row)
    return ratings, projects


def defect_rate(project):
    return project[DEFECTS] / project[SIZE]


def comparable_projects(profile, projects):
    return [
        row for row in projects
        if row["id"] != profile["id"] and 0.5 <= row[SIZE] / profile[SIZE] <= 2
    ]


def estimate(profile, peers, ratings):
    def distance(peer):
        # A twofold size gap has the same weight as three rating mismatches.
        size_gap = abs(math.log2(peer[SIZE] / profile[SIZE]))
        mismatches = sum(
            profile[name] is None or profile[name] != peer[name] for name in ratings
        )
        return 3 * size_gap + mismatches, int(peer["id"])

    matches = sorted(peers, key=distance)[:NEIGHBORS]
    return (
        median(row[EFFORT] / row[SIZE] for row in matches) * profile[SIZE],
        median(defect_rate(row) for row in matches),
        ", ".join(row["id"] for row in matches),
    )


def find_fix(profile, peers, ratings, measure, limit):
    # Try combinations of upgrades supported together by a same-size peer.
    # Leave all other planning ratings and the scope at their starting values.
    candidates = set()
    for peer in peers:
        upgrades = [
            (name, peer[name]) for name in LEVERS
            if profile[name] in LEVELS and peer[name] in LEVELS
            and LEVELS.index(peer[name]) > LEVELS.index(profile[name])
        ]
        for count in range(1, len(upgrades) + 1):
            candidates.update(combinations(upgrades, count))

    def steps(edits):
        return sum(LEVELS.index(value) - LEVELS.index(profile[name])
                   for name, value in edits)

    qualifying = []
    for edits in candidates:
        comparable = [
            row for row in peers
            if all(row[name] == value for name, value in edits)
        ]
        if len(comparable) < NEIGHBORS:
            continue
        revised = estimate({**profile, **dict(edits)}, comparable, ratings)
        if revised[measure] <= limit:
            cost = (len(edits), steps(edits)) if measure == 0 else (steps(edits), len(edits))
            qualifying.append((cost, revised[measure], edits, revised))
    if qualifying:
        _, _, edits, revised = min(qualifying)
        return edits, revised


def show_case(profile, projects, ratings, measure):
    peers = comparable_projects(profile, projects)
    print(f"Example uses the planning profile of archive project {profile['id']}, "
          f"at {profile[SIZE]:g} thousand lines of code.")
    if len(peers) < NEIGHBORS:
        print("There are too few similar-sized projects to estimate a change.")
        return

    if measure == 0:
        limit = BUDGET
        unit = "staff-months"
        print(f"Assumed budget is {limit:,} staff-months.")
    else:
        limit = quantiles([defect_rate(row) for row in peers], n=4,
                          method="inclusive")[0]
        unit = "recorded defects per thousand lines"
        print(f"The example project had {defect_rate(profile):,.2f} {unit}.")
        print(f"The best quarter of the {len(peers)} similar-sized projects "
              f"sets a target of {limit:,.2f} or fewer.")

    baseline = estimate(profile, peers, ratings)
    precision = 1 if measure == 0 else 2
    print(f"Starting estimate is {baseline[measure]:,.{precision}f} {unit} "
          f"from projects {baseline[2]}.")
    if baseline[measure] <= limit:
        print("The starting estimate already meets the target.")
        return

    fix = find_fix(profile, peers, ratings, measure, limit)
    if fix is None:
        print("None of the upgrades with five supporting projects meets the target.")
        return

    edits, revised = fix
    for name, value in edits:
        print(f"Raise {LEVERS[name]} from {RATING_NAMES[profile[name]]} "
              f"to {RATING_NAMES[value]}.")
    print(f"Revised estimate is {revised[measure]:,.{precision}f} {unit} "
          f"from projects {revised[2]}.")
    if measure == 0:
        print(f"That leaves {limit - revised[0]:,.1f} staff-months below the cap.")
    else:
        print(f"The same comparison puts delivery effort at {revised[0]:,.1f} "
              f"staff-months, versus {baseline[0]:,.1f} at the starting ratings.")


def main():
    ratings, projects = read_projects()
    examples = {row["id"]: row for row in projects}

    print("1. Smallest change to bring the proposal within budget")
    show_case(examples["50"], projects, ratings, measure=0)
    print("\n2. Cheapest change to reach the best teams' defect rate")
    show_case(examples["39"], projects, ratings, measure=1)

    print("\nBoth examples keep scope and requirements fixed and leave the example "
          "project out of its own comparison. The estimates use median rates from "
          "five peers, matched on size and planning ratings. Peers are between half "
          "and twice the example size. Revised estimates use "
          "peers that have the proposed ratings.")
    print("For budget, smallest means changing the fewest ratings, then taking "
          "the fewest rating steps. For quality, each rating step counts equally "
          "as a proxy for cost because the archive gives no upgrade prices. "
          "These comparisons show what similar projects achieved. The effect of "
          "making the change on a new project is uncertain.")


if __name__ == "__main__":
    main()
