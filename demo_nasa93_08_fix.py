"""Suggest historical what-if options for two illustrative NASA93 projects."""

from itertools import combinations
from pathlib import Path
from statistics import median

import ezr


# These ratings describe practices Morgan can discuss with the project leads.
ACTIONS = {
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "tool": "software tools",
    "site": "coordination across sites",
}
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def predict(table, peers, profile, outcome, size):
    """Estimate the outcome from the five closest input profiles."""
    nearest = sorted(
        peers,
        key=lambda row: (
            ezr.xdist(table, row, profile),
            abs(size / row[SIZE] - 1),
        ),
    )[:5]
    return median(row[outcome] / row[SIZE] for row in nearest) * size


def find_fix(table, peers, row, outcome, target):
    editable = [col.at for col in table.x
                if col.txt in ACTIONS and row[col.at] in LEVELS]
    levels = tuple(LEVELS)
    for count in (1, 2):
        options = []
        for columns in combinations(editable, count):
            # Use combinations of ratings that actually co-occurred among peers.
            observed = sorted({tuple(peer[at] for at in columns) for peer in peers})
            for values in observed:
                if any(value not in LEVELS or levels.index(value) <= levels.index(row[at])
                       for at, value in zip(columns, values)):
                    continue
                profile = row.copy()
                for at, value in zip(columns, values):
                    profile[at] = value
                estimate = predict(table, peers, profile, outcome, row[SIZE])
                if estimate <= target:
                    changes = tuple(zip(columns, values))
                    steps = sum(levels.index(value) - levels.index(row[at])
                                for at, value in changes)
                    options.append((steps, estimate, changes))
        if options:
            _, estimate, changes = min(options)
            return estimate, changes
    return None


def run_case(table, outcome_name, heading, best_quarter):
    outcome = table.names.index(outcome_name)
    unit = "defects" if best_quarter else "staff-months"
    cases = []
    for row in table.rows:
        size = row[SIZE]
        if size == "?" or size <= 0:
            continue
        peers = [
            peer for peer in table.rows
            if peer is not row and peer[SIZE] != "?" and peer[outcome] != "?"
            and size / 2 <= peer[SIZE] <= size * 2
        ]
        if len(peers) < 10:
            continue
        rates = sorted(peer[outcome] / peer[SIZE] for peer in peers)
        benchmark = rates[(len(rates) - 1) // 4] if best_quarter else median(rates)
        target = benchmark * size
        baseline = predict(table, peers, row, outcome, size)
        if baseline > target and (
            not best_quarter or (row[outcome] != "?" and row[outcome] > target)
        ):
            cases.append((baseline / target, row, peers, baseline, target))

    print(heading)
    for _, row, peers, baseline, target in sorted(cases, key=lambda case: -case[0]):
        fix = find_fix(table, peers, row, outcome, target)
        if fix is None:
            continue
        estimate, changes = fix
        print(f"  Example project {row[ID]} ({row[SIZE]:g} thousand lines of code).")
        if best_quarter:
            print(f"  Historical record {row[outcome]:,g} defects.")
        print(f"  Current estimate {baseline:,.1f} {unit}. Target {target:,.1f} {unit}.")
        for at, value in changes:
            print(f"  Change {ACTIONS[table.names[at]]} from "
                  f"{LEVELS.get(row[at], row[at])} to {LEVELS.get(value, value)}.")
        print(f"  After {len(changes)} rating change(s), the estimate is {estimate:,.1f} {unit}.")
        return
    print("  No example met the target with up to two practice changes.")


if __name__ == "__main__":
    table = ezr.Tbl(ezr.csv(str(Path(__file__).parent / "data" / "nasa93dem.csv")))
    SIZE = table.names.index("Kloc+")
    ID = table.names.index("idX")
    print("NASA93 examples using historical projects within half to twice the example's size.")
    print("The estimates use the median outcome per thousand lines among the five")
    print("closest projects by input ratings, scaled to the example's size.\n")
    run_case(table, "Effort-", "What is the smallest change to bring effort in line?", False)
    print("  The assumed budget uses the median effort rate among size peers.\n")
    run_case(table, "Defects-", "What is the cheapest change to reach top-team quality?", True)
    print("  The quality target uses the lower quartile of defect rates among size peers.")
    print("\nThe search considers up to two practice upgrades seen among size peers.")
    print("Cost is ranked by the fewest ratings changed, then the fewest rating levels")
    print("raised. The data contain no implementation prices. Estimates use historical")
    print("comparisons and cannot establish what a change will cause.")
