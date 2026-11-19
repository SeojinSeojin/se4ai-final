"""Find small changes to a sample NASA93 proposal and a high-defect setup."""

from pathlib import Path
from statistics import mean, quantiles

import ezr
from demo_nasa93_02_guess import OUTCOMES
from demo_nasa93_05_blame import LABELS, RATINGS
from demo_nasa93_06_justify import closest
from demo_nasa93_07_choose import SETUP


LEVEL = {rating: step for step, rating in enumerate(RATINGS)}
BUDGET_LEVERS = (*SETUP, "pvol", "time", "stor")


def show_changes(table, original, revised, columns):
    labels = dict(zip((col.at for col in table.x), LABELS, strict=True))
    for at in columns:
        if original[at] != revised[at]:
            print(f"  {labels[at]} — {RATINGS[original[at]]} to {RATINGS[revised[at]]}.")


def budget_fix(table, proposal, size, effort, defects, year):
    history = ezr.clone(table, [
        row for row in table.rows if row[year] < proposal[year]
        and all(row[at] != "?" for at in (size, effort, defects))
    ])
    history.x = [col for col in history.x if proposal[col.at] != "?"]
    history.x.append(history.cols[size])

    def estimate(row):
        peers = closest(history, row)
        return mean(peer[effort] for peer in peers), mean(peer[defects] for peer in peers)

    ceiling = quantiles([row[effort] for row in history.rows], method="inclusive")[2]
    before, bugs_before = estimate(proposal)
    project_id = table.names.index("idX")
    print(f"How can sample proposal {proposal[project_id]} get within budget?")
    print(f"  The estimate is {before:,.1f} staff-months. With no approved budget supplied, "
          f"use {ceiling:,.1f} staff-months, the 75th percentile of earlier projects.")
    candidates = []
    for col in history.x:
        if col.txt not in BUDGET_LEVERS:
            continue
        current = LEVEL[proposal[col.at]]
        for rating in col.has:
            step = LEVEL[rating] - current
            # Try capability improvements or reductions in platform constraints.
            if (col.txt in SETUP and step <= 0) or (col.txt not in SETUP and step >= 0):
                continue
            revised = proposal.copy()
            revised[col.at] = rating
            staffing, bugs = estimate(revised)
            if staffing <= ceiling:
                candidates.append((abs(step), staffing, bugs, col.at, revised))
    if not candidates:
        print("  None of the single-rating changes tested meets the ceiling.")
        return
    steps, staffing, bugs, at, revised = min(candidates)
    unit = "level" if steps == 1 else "levels"
    print(f"  The smallest change tested that meets the ceiling moves one rating "
          f"by {steps} {unit}. Ties favor the lower staffing estimate.")
    show_changes(table, proposal, revised, (at,))
    print(f"  At the same planned size and required reliability, the revised match "
          f"averages {staffing:,.1f} staff-months. Estimated defects go from "
          f"{bugs_before:,.0f} to {bugs:,.0f}.")


def quality_fix(table, size, defects):
    project_id = table.names.index("idX")
    setup = [table.names.index(name) for name in SETUP]
    rows = [row for row in table.rows if row[size] != "?" and row[size] > 0
            and row[defects] != "?" and all(row[at] in LEVEL for at in setup)]

    def density(row):
        return row[defects] / row[size]

    example = max(rows, key=density)
    cutoff = quantiles([density(row) for row in rows], method="inclusive")[0]
    best = [row for row in rows if density(row) <= cutoff]
    # For equally costly setups, use size and the other project ratings.
    context = ezr.clone(table, rows)
    context.x = [col for col in context.x if col.at not in setup]
    context.x.append(context.cols[size])

    candidates = []
    for peer in best:
        steps = [LEVEL[peer[at]] - LEVEL[example[at]] for at in setup]
        if min(steps) >= 0 and sum(steps) > 0:
            candidates.append((sum(steps), ezr.xdist(context, example, peer), peer[project_id], peer))

    print("\nWhat is the cheapest way for a buggy team to match a top team's setup?")
    print(f"  Project {example[project_id]} is the example, at {density(example):.1f} recorded defects "
          f"per thousand lines. The best quarter had {cutoff:.1f} or fewer.")
    print("  The archive has no price for changing a rating. Count one cost unit per "
          "rating level improved across the team and tooling settings.")
    if not candidates:
        print("  No best-quarter setup can be reached through improvements alone.")
        return
    cost, _, _, peer = min(candidates)
    unit = "step" if cost == 1 else "steps"
    print(f"  The cheapest improvement takes {cost} rating {unit} and matches "
          f"the team and tooling ratings of project {peer[project_id]}.")
    show_changes(table, example, peer, setup)
    print(f"  That project recorded {density(peer):.1f} defects per thousand lines "
          f"on {peer[size]:g} thousand lines, versus {example[size]:g} for the example.")


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    size, effort, defects, year = map(table.names.index, ("Kloc+", *OUTCOMES, "YearX"))
    # Reuse the held-out proposal from the earlier budget review.
    project_id = table.names.index("idX")
    proposal = next(row for row in table.rows if row[project_id] == 51)
    budget_fix(table, proposal, size, effort, defects, year)
    quality_fix(table, size, defects)
    print("\nThese historical comparisons show what to investigate. Actual savings and "
          "defect reductions would depend on whether the changes work on your project.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
