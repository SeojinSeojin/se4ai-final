"""Find small, historically supported changes for two NASA93 example projects."""

from itertools import combinations, product
from pathlib import Path
from statistics import median, quantiles

import ezr


RATINGS = ("vl", "l", "n", "h", "vh", "xh")
LABELS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high",
}
# Levers the program office can fund or put into a project plan.
LEVERS = {
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "applications experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
    "site": "multisite collaboration support",
}


def estimate(table, peers, row, outcome, size):
    """Take the median rate among the five closest profiles, including ties."""
    ranked = sorted((ezr.xdist(table, row, peer), peer[outcome] / peer[size])
                    for peer in peers)
    cutoff = ranked[4][0]
    rates = [rate for distance, rate in ranked if distance <= cutoff]
    return median(rates) * row[size], len(rates)


def scenarios(table, row, peers):
    """Try up to two upgrades whose proposed ratings occur together in the cohort."""
    options = []
    for col in table.x:
        if col.txt not in LEVERS or row[col.at] not in RATINGS:
            continue
        start = RATINGS.index(row[col.at])
        levels = {peer[col.at] for peer in peers}
        upgrades = [(col, rating, step) for step, rating in
                    enumerate(RATINGS[start + 1:], 1) if rating in levels]
        if upgrades:
            options.append(upgrades)

    for count in (1, 2):
        for fields in combinations(options, count):
            for edits in product(*fields):
                if any(all(peer[col.at] == value for col, value, _ in edits)
                       for peer in peers):
                    changed = row.copy()
                    for col, value, _ in edits:
                        changed[col.at] = value
                    yield edits, changed


def analyze(table, project_id, goal):
    size = table.names.index("Kloc+")
    outcome = table.names.index(goal)
    row = next(row for row in table.rows if row[0] == project_id)
    # Keep the example out of its own reference set and preserve its planned size.
    eligible = [peer for peer in table.rows if peer is not row
                and peer[size] != "?" and peer[size] > 0 and peer[outcome] != "?"]
    peers = sorted(eligible, key=lambda peer: abs(peer[size] - row[size]))[:25]
    rates = [peer[outcome] / peer[size] for peer in peers]
    budget = goal == "Effort-"
    target_rate = median(rates) if budget else quantiles(rates, n=4, method="inclusive")[0]
    target = target_rate * row[size]
    baseline, baseline_support = estimate(table, peers, row, outcome, size)
    options = []
    if baseline > target:
        for edits, changed in scenarios(table, row, peers):
            prediction, support = estimate(table, peers, changed, outcome, size)
            if prediction <= target:
                cost = len(edits) if budget else sum(step for _, _, step in edits)
                tie_cost = sum(step for _, _, step in edits) if budget else len(edits)
                options.append((cost, tie_cost, prediction, support, edits))

    unit = "staff-months" if budget else "defects"
    benchmark = "assumed budget at the peer median" if budget else "best-quarter cutoff"
    print(f"Project {project_id} ({row[size]:g} thousand lines)")
    print(f"Current estimate is {baseline:,.1f} {unit} ({baseline_support} close matches).")
    print(f"The {benchmark} is {target:,.1f} {unit} at this size.")
    if baseline <= target:
        print("The current estimate already meets the target.")
    elif not options:
        print("No supported upgrade of up to two ratings reaches the target.")
    else:
        _, _, prediction, support, edits = min(options, key=lambda option: option[:3])
        print("Recommended change")
        for col, value, step in edits:
            print(f"  Raise {LEVERS[col.txt]} from {LABELS[row[col.at]]} to "
                  f"{LABELS[value]} ({step} rating {'step' if step == 1 else 'steps'}).")
        print(f"Revised estimate is {prediction:,.1f} {unit} ({support} close matches), "
              f"down {baseline - prediction:,.1f}.")


def main():
    table = ezr.Tbl(ezr.csv(str(Path(__file__).with_name("data") / "nasa93dem.csv")))
    print("NASA93 planning examples using two historical projects as stand-ins")
    print("For each example, we use the 25 other projects closest in size. Estimates "
          "use the median outcome per thousand lines from the five closest profiles "
          "in that group, including ties, and scale it to the example's size.")
    print("The recommendations are historical comparisons and need validation before sign-off.")
    print("\n1. What is the smallest change that gets the proposal within budget?")
    print("Smallest means fewest ratings changed, then fewest total rating steps.")
    analyze(table, 36, "Effort-")
    print("\n2. What is the cheapest change that brings defects in line with our best teams?")
    print("With no intervention prices, each rating step counts as one unit of cost.")
    print("The target is the cutoff for the quarter of comparable projects "
          "with the fewest defects per thousand lines.")
    analyze(table, 15, "Defects-")


if __name__ == "__main__":
    main()
