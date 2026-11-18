"""Search historical analogues for small, actionable changes to NASA93 cases."""

from itertools import product
from math import ceil
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
RATINGS = ("vl", "l", "n", "h", "vh", "xh")
LABELS = ("very low", "low", "nominal", "high", "very high", "extra high")
LEVERS = {
    "pmat": "process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
}


def estimate(table, profile, outcome):
    ranked = sorted((ezr.xdist(table, profile, row), outcome(row))
                    for row in table.rows)
    cutoff = ranked[2][0]
    outcomes = [value for distance, value in ranked if distance <= cutoff]
    return median(outcomes), len(outcomes)


def search(table, profile, outcome, target, cheapest):
    columns = [col for col in table.x
               if col.txt in LEVERS and profile[col.at] in RATINGS]
    starts = [RATINGS.index(profile[col.at]) for col in columns]
    options = [
        [start, *(level for level in range(start + 1, len(RATINGS))
                  if RATINGS[level] in col.has)]
        for col, start in zip(columns, starts)
    ]

    def cost(levels):
        steps = sum(level - start for level, start in zip(levels, starts))
        changes = sum(level != start for level, start in zip(levels, starts))
        return (steps, changes) if cheapest else (changes, steps)

    best = None
    for levels in sorted(product(*options), key=cost):
        price = cost(levels)
        if best is not None and price > best[0]:
            break
        changes = [(col, start, level) for col, start, level
                   in zip(columns, starts, levels) if start != level]
        revised = profile.copy()
        for col, _, level in changes:
            revised[col.at] = RATINGS[level]
        predicted, support = estimate(table, revised, outcome)
        if predicted <= target and (best is None or predicted < best[1]):
            best = price, predicted, support, changes
    return best


def answer(archive, record, budget=None):
    size, effort, defects = (archive.names.index(name)
                             for name in ("Kloc+", "Effort-", "Defects-"))
    profile = archive.rows[record - 1]
    kloc = profile[size]
    quality = budget is None

    def outcome(row):
        return row[defects] / row[size] if quality else row[effort]

    goal = defects if quality else effort
    peers = ezr.clone(archive, [
        row for index, row in enumerate(archive.rows, 1)
        if index != record and row[size] != "?" and row[goal] != "?"
        and 0.7 * kloc <= row[size] <= 1.3 * kloc
    ])
    unit = "defects per 1,000 lines" if quality else "staff-months"
    question = ("Buggy team — cheapest change to reach the best peers"
                if quality else "Over-budget proposal — smallest change to meet the cap")
    print(f"\n{question}")
    print(f"  Example record {record}, {kloc:g} thousand lines of code, "
          f"{len(peers.rows)} similar-size historical peers.")
    if len(peers.rows) < 3:
        print("  At least three comparable records are needed for an estimate.")
        return
    benchmark = sorted(outcome(row) for row in peers.rows)
    target = benchmark[ceil(len(benchmark) / 4) - 1] if quality else budget
    baseline, support = estimate(peers, profile, outcome)
    target_name = "Best-quarter cutoff" if quality else "Assumed budget cap"
    print(f"  {target_name} {target:.1f} {unit}. Baseline estimate "
          f"{baseline:.1f} {unit} ({support} closest peers).")
    if baseline <= target:
        print("  The baseline meets the target. No change is needed.")
        return
    best = search(peers, profile, outcome, target, cheapest=quality)
    if best is None:
        print("  No combination of the observed rating improvements meets the target.")
        return
    _, predicted, support, changes = best
    for col, start, level in changes:
        print(f"  Raise {LEVERS[col.txt]} from {LABELS[start]} to {LABELS[level]}.")
    steps = sum(level - start for _, start, level in changes)
    print(f"  Revised estimate {predicted:.1f} {unit} ({support} closest peers).")
    print(f"  This changes {len(changes)} of the {len(LEVERS)} candidate ratings "
          f"and costs {steps} on the rating-step scale.")
    if not quality:
        print(f"  That leaves {target - predicted:.1f} staff-months below the cap.")


def main():
    archive = ezr.Tbl(ezr.csv(str(DATA)))
    print("NASA93 examples for Morgan")
    print("Estimates use the median of the three closest historical profiles "
          "(including ties) within 30% of the same code size. "
          "The example itself is held out.")
    print("Code size and other project requirements stay fixed. Smallest means "
          "fewest ratings changed. Cheapest uses rating steps as a proxy because "
          "the archive has no prices for interventions.")
    # Selected historical profiles illustrate each decision in the absence of
    # a current proposal, team profile, or budget supplied by the client.
    answer(archive, record=31, budget=100)
    answer(archive, record=37)
    print("\nThese historical comparisons give planning estimates. "
          "The effect of implementing a change still needs to be verified.")


if __name__ == "__main__":
    main()
