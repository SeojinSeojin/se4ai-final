"""Historical counterfactual examples for NASA software budget reviews."""

from pathlib import Path
from statistics import median
import math

import ezr


DATA = Path(__file__).with_name("data") / "nasa93dem.csv"
LEVELS = ("vl", "l", "n", "h", "vh", "xh")
LEVEL_NAMES = dict(zip(LEVELS, ("very low", "low", "nominal", "high",
                               "very high", "extra high")))
LEVERS = {
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "tool": "software tool support",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
}


def routes(node, conditions=()):
    """Yield each terminal group and the tests needed to reach it."""
    if not node.kids:
        yield node, conditions
        return
    for child, required in zip(node.kids, (True, False)):
        yield from routes(child, conditions + ((node.at, node.go, required),))


def edits_to_reach(row, group, conditions, names):
    """Find the cheapest supported upgrade on each field constrained by a path."""
    edited = row.copy()
    changes = []
    for at in sorted({at for at, _, _ in conditions}):
        tests = [(test, required) for field, test, required in conditions if field == at]
        if all(test(edited) == required for test, required in tests):
            continue
        before = edited[at]
        if names[at] not in LEVERS or before not in LEVELS:
            return None
        supported = {peer[at] for peer in group.rows}
        start = LEVELS.index(before)
        for after in LEVELS[start + 1:]:
            if after in supported:
                edited[at] = after
                if all(test(edited) == required for test, required in tests):
                    changes.append((at, before, after, LEVELS.index(after) - start))
                    break
        else:
            return None
    return changes


def assess(history, case, quality):
    names = history.names
    size_at = names.index("Kloc+")
    effort_at = names.index("Effort-")
    defects_at = names.index("Defects-")
    size = case[size_at]
    outcome_at = defects_at if quality else effort_at
    peers = sorted(
        (row for row in history.rows if row is not case
         and row[size_at] != "?" and row[size_at] > 0 and row[outcome_at] != "?"),
        key=lambda row: abs(math.log(row[size_at] / size)),
    )[:40]

    def outcome(row):
        if quality:
            return row[defects_at] / row[size_at]
        return row[effort_at]

    # Fit a separate tree for each decision. Size defines the peer set.
    inputs = [col.at for col in history.x]
    model = ezr.Tbl([[names[at] for at in inputs] + ["Outcome-"]]
                    + [[row[at] for at in inputs] + [outcome(row)] for row in peers])
    proposal = [case[at] for at in inputs]
    tree = ezr.tree(model, model.rows)
    current = ezr.leaf(tree, proposal)

    def estimate(group):
        return median(row[-1] for row in group.rows)

    scores = sorted(outcome(row) for row in peers)
    target = scores[(len(scores) - 1) // 4] if quality else median(scores)
    current_estimate = estimate(current)
    if current_estimate <= target or (quality and current_estimate <= median(scores)):
        return None

    options = []
    for group, conditions in routes(tree):
        if estimate(group) <= target:
            changes = edits_to_reach(proposal, group, conditions, model.names)
            if changes:
                steps = sum(change[-1] for change in changes)
                cost = (steps, len(changes)) if quality else (len(changes), steps)
                options.append((cost, -len(group.rows), estimate(group), changes))
    if not options:
        return None
    _, negative_count, revised, changes = min(options)
    return current_estimate, target, revised, len(current.rows), -negative_count, [
        (model.names[at], before, after, steps) for at, before, after, steps in changes
    ]


def report(history, quality):
    # With no live proposal supplied, use the first historical case that illustrates
    # an actionable recommendation. Its outcomes are excluded from its model.
    for case in history.rows:
        size = case[history.names.index("Kloc+")]
        if size != "?" and size > 0 and (answer := assess(history, case, quality)):
            break
    else:
        print("No supported upgrade met the benchmark for any example.")
        return

    current, target, revised, current_count, revised_count, changes = answer
    units = "defects per 1,000 lines" if quality else "staff-months"
    benchmark = "top-quarter cutoff among size peers" if quality else "median among size peers"
    print(f"Historical example {case[0]} at {size:g} thousand lines of code")
    print(f"  Current estimate: {current:,.1f} {units} ({current_count} projects).")
    print(f"  Target: {target:,.1f} {units} ({benchmark}).")
    for name, before, after, _ in changes:
        print(f"  Raise {LEVERS[name]} from {LEVEL_NAMES[before]} to {LEVEL_NAMES[after]}.")
    print(f"  Revised estimate: {revised:,.1f} {units} ({revised_count} projects).")
    steps = sum(change[-1] for change in changes)
    print(f"  Change required: {len(changes)} rating(s), {steps} total rating level(s).")


def main():
    history = ezr.Tbl(ezr.csv(str(DATA)))
    print("Examples use the first historical case with a supported fix for each question.")
    print("Estimates are group medians from trees fitted to the 40 closest projects by")
    print("relative code size, excluding the example itself. Size and other ratings stay fixed.")
    print("Historical estimates describe associations. Upgrade prices were unavailable.")
    print("\nWhat is the smallest change to bring a proposal in line with budget?")
    print("The benchmark stands in for a budget. Fewest rating changes wins, then fewest levels.")
    report(history, quality=False)
    print("\nWhat is the cheapest change to look like our best teams on defects?")
    print("The example starts above the peer median for defects per 1,000 lines.")
    print("Total rating levels moved stand in for cost. Ties favor fewer rating changes.")
    report(history, quality=True)


if __name__ == "__main__":
    main()
