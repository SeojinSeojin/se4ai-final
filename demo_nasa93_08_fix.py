"""Find small, historically supported changes for two NASA93 examples."""

from itertools import combinations
from math import log2
from pathlib import Path
from statistics import median, quantiles

import ezr


LEVERS = {
    "pmat": "process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tooling",
}
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}
LEVEL_RANK = {level: rank for rank, level in enumerate(LEVELS)}


def plans(proposal, peers, levers):
    """Try every subset of upgrades observed together in a comparable project."""
    options = {()}
    for peer in peers:
        upgrades = tuple(
            (at, peer[at])
            for at in levers
            if proposal[at] in LEVELS and peer[at] in LEVELS
            and LEVEL_RANK[peer[at]] > LEVEL_RANK[proposal[at]]
        )
        for count in range(1, len(upgrades) + 1):
            options.update(combinations(upgrades, count))
    return options


def estimate(table, proposal, peers, size, outcome, edits):
    scenario = proposal.copy()
    for at, level in edits:
        scenario[at] = level
    nearest = sorted(
        peers,
        key=lambda row: (
            ezr.xdist(table, scenario, row) ** 2
            + log2(row[size] / scenario[size]) ** 2 / len(table.x)
        ),
    )[:5]
    # Compare rates and rescale to the original project's size.
    return median(row[outcome] / row[size] for row in nearest) * proposal[size]


def answer(table, proposal, size, outcome, levers, quality):
    peers = [
        row for row in table.rows
        if row is not proposal and row[size] != "?" and row[outcome] != "?"
        and 0.5 <= row[size] / proposal[size] <= 2
    ]
    if len(peers) < 5:
        return False
    rates = [row[outcome] / row[size] for row in peers]
    target = (quantiles(rates, n=4, method="inclusive")[0] if quality
              else median(rates)) * proposal[size]
    baseline = estimate(table, proposal, peers, size, outcome, ())
    if baseline <= target:
        return False

    def cost(edits):
        steps = sum(LEVEL_RANK[level] - LEVEL_RANK[proposal[at]]
                    for at, level in edits)
        return (steps, len(edits)) if quality else (len(edits), steps)

    feasible = []
    for edits in plans(proposal, peers, levers) - {()}:
        predicted = estimate(table, proposal, peers, size, outcome, edits)
        if predicted <= target:
            feasible.append((cost(edits), predicted, edits))
    if not feasible:
        return False

    _, predicted, edits = min(feasible)
    unit = "defects" if quality else "staff-months"
    benchmark = "best-quarter defect benchmark" if quality else "planning budget"
    print(f"Historical stand-in: project {proposal[0]} "
          f"({proposal[size]:g} thousand lines of code).")
    print(f"Estimated today: {baseline:,.1f} {unit}. "
          f"Illustrative {benchmark}: {target:,.1f} {unit}.")
    print("Make these changes:")
    for at, level in edits:
        print(f"  - Raise {levers[at]} from {LEVELS[proposal[at]]} to {LEVELS[level]}.")
    print(f"With the changes: {predicted:,.1f} {unit}, "
          f"an estimated {target - predicted:,.1f} below the target.")
    return True


def main():
    table = ezr.Tbl(ezr.csv(str(Path(__file__).with_name("data") / "nasa93dem.csv")))
    size, effort, defects = (table.names.index(name)
                             for name in ("Kloc+", "Effort-", "Defects-"))
    levers = {col.at: LEVERS[col.txt] for col in table.x if col.txt in LEVERS}

    for title, outcome, quality in (
        ("What is the smallest change that brings the proposal within budget?",
         effort, False),
        ("What is the cheapest change that puts the team near our best teams?",
         defects, True),
    ):
        print(title)
        projects = sorted(
            (row for row in table.rows if row[size] != "?" and row[outcome] != "?"
             and 15 <= row[size] <= 40),
            key=lambda row: row[outcome] / row[size], reverse=True,
        )
        if not any(answer(table, row, size, outcome, levers, quality)
                   for row in projects):
            print("No qualifying upgrade was found for the example projects.")
        print()

    print("No live proposal, team ratings, or budget were supplied. The examples "
          "use high-rate historical projects between 15 and 40 thousand lines.")
    print("The planning budget uses the median effort rate for similarly sized "
          "projects. The quality target uses the lowest-quarter defect rate cutoff. "
          "Both compare projects from half to twice the example's size.")
    print("Smallest means the fewest ratings changed. Cheapest means the fewest "
          "rating steps, a proxy because upgrade prices are unavailable.")
    print("Estimates use the median rate of five nearby historical projects. "
          "Scope and other ratings stay fixed in each comparison. "
          "Historical similarities cannot establish what an upgrade will cause.")


if __name__ == "__main__":
    main()
