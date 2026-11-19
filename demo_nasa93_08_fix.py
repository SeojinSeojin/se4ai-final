"""Find a smaller affordable scope and a low-defect team setup in NASA93."""

from random import Random
from statistics import quantiles

import ezr
from demo_nasa93_02_guess import NEIGHBORS
from demo_nasa93_04_flow import DATA, DEMO_LIMITS, INPUTS, PANEL_SIZE, TARGETS, estimate
from demo_nasa93_05_blame import DRIVERS, RATINGS
from demo_nasa93_07_choose import SETUP, SIZE


def budget_fix(table, size, project_id):
    shuffled = table.rows.copy()
    Random(42).shuffle(shuffled)
    panel, archive = shuffled[:PANEL_SIZE], shuffled[PANEL_SIZE:]
    budget = DEMO_LIMITS[0]

    def effort(row):
        value, = estimate(table.names, archive, row, INPUTS, TARGETS[:1])
        return value

    print("1. What is the smallest scope cut that brings the proposal within budget?")
    for proposal in panel:
        if proposal[size] == "?":
            continue
        baseline = effort(proposal)
        if baseline is not None and baseline > budget:
            break
    else:
        print("None of the example proposals has an effort estimate above budget.")
        return

    planned = proposal[size]
    print(f"Example project {proposal[project_id]} plans {planned:g} thousand lines. "
          f"Its estimate is {baseline:,.1f} staff-months against a {budget:,} staff-month budget.")
    print(f"I checked smaller scopes in steps of 100 lines, averaging effort from the "
          f"{min(NEIGHBORS, len(archive))} completed projects closest in size each time.")
    revised = proposal.copy()
    for cut in range(1, int(planned * 10) + 1):
        revised[size] = round(planned - cut / 10, 6)
        forecast = effort(revised)
        if forecast is not None and forecast <= budget:
            print(f"Defer {cut * 100:,} lines and target {revised[size]:g} thousand lines. "
                  f"The estimate falls to {forecast:,.1f} staff-months. "
                  "Every smaller cut tested still exceeded budget.")
            return
    print("None of the smaller scopes tested brings the estimate within budget.")


def quality_fix(table, size, project_id):
    defects = table.names.index(TARGETS[1])
    setup = [table.names.index(name) for name in SETUP]
    levels = {rating: step for step, rating in enumerate(RATINGS)}
    rates = [
        (row[defects] / row[size], row) for row in table.rows
        if row[size] != "?" and row[size] > 0 and row[defects] != "?"
    ]
    cutoff = quantiles([rate for rate, _ in rates], method="inclusive")[0]
    rate, example = max(rates, key=lambda item: item[0])

    print("\n2. What is the cheapest setup change that looks like our best teams?")
    print(f"Example project {example[project_id]} had the archive's highest recorded defect "
          f"rate, {rate:.1f} per thousand lines. The best quarter recorded {cutoff:.1f} or fewer.")
    print("I compare projects between half and twice its size. Each one-level change to "
          "a team or process rating costs one step in this comparison. The archive has "
          "no prices for making those changes.")

    def steps(peer):
        return sum(abs(levels[example[i]] - levels[peer[i]]) for i in setup)

    peers = [
        (density, row) for density, row in rates
        if density <= cutoff and example[size] / 2 <= row[size] <= example[size] * 2
        and all(example[i] in levels and row[i] in levels for i in setup)
    ]
    if not peers:
        print("No comparably sized project in the best quarter has enough setup data.")
        return
    density, peer = min(peers, key=lambda item: (
        steps(item[1]), abs(item[1][size] - example[size]), item[0]
    ))
    print(f"The cheapest match takes {steps(peer)} rating steps. Project {peer[project_id]} "
          f"recorded {density:.1f} defects per thousand lines at {peer[size]:g} thousand lines, "
          f"compared with {example[size]:g} thousand lines for the example.")
    for i in setup:
        if example[i] != peer[i]:
            print(f"  Change {DRIVERS[table.names[i]]} from {RATINGS[example[i]]} "
                  f"to {RATINGS[peer[i]]}.")
    print("The peer's defect rate is historical. Other project conditions may contribute to the gap.")


def main():
    table = ezr.Tbl(ezr.csv(DATA))
    size = table.names.index(SIZE)
    project_id = table.names.index("idX")
    budget_fix(table, size, project_id)
    quality_fix(table, size, project_id)


if __name__ == "__main__":
    main()
