"""Find small planning changes using NASA93 project precedents."""

from heapq import nsmallest
from itertools import product
from pathlib import Path
from statistics import quantiles

import ezr
from demo_marketing_02_guess import NEIGHBORS
from demo_nasa93_02_guess import closest_customers
from demo_nasa93_04_flow import INITIAL_HISTORY, TARGETS
from demo_nasa93_05_blame import DRIVER_LABELS, RATING_LABELS
from demo_nasa93_06_justify import size_adjusted_median


LEVERS = ("pmat", "acap", "pcap", "apex", "plex", "ltex", "tool")
RATINGS = ("vl", "l", "n", "h", "vh", "xh")


def find_fix(source, history, example, size, target, limit):
    inputs = {col.txt for col in source.x if example[col.at] != "?"} | {"Kloc+"}
    training, _, peers = closest_customers(source.names, history, example, inputs, TARGETS)

    def estimate(rows):
        return size_adjusted_median(rows, target, size, example[size])

    before = estimate(peers)
    if before <= limit:
        return before, None

    columns = [source.names.index(name) for name in LEVERS if name in inputs]
    options = [
        sorted({example[i]} | {row[i] for row in history if row[i] in RATINGS
                               and RATINGS.index(row[i]) > RATINGS.index(example[i])})
        for i in columns
    ]
    candidates = []
    for ratings in product(*options):
        changes = tuple((i, value) for i, value in zip(columns, ratings)
                        if value != example[i])
        if changes:
            steps = sum(RATINGS.index(value) - RATINGS.index(example[i])
                        for i, value in changes)
            candidates.append((steps, len(changes), changes))

    for steps, _, changes in sorted(candidates):
        revised = example.copy()
        for i, value in changes:
            revised[i] = value
        peers = nsmallest(NEIGHBORS, training.rows,
                          key=lambda row: ezr.xdist(training, revised, row))
        after = estimate(peers)
        if after <= limit:
            return before, (steps, changes, after)
    return before, None


def report(source, example, size, before, fix, limit, unit):
    project = example[source.names.index("idX")]
    print(f"  NASA93 project {project}, at {example[size]:g} thousand lines of code.")
    print(f"  Current estimate {before:,.1f} {unit}. Target at most {limit:,.1f}.")
    if fix is None:
        print("  None of the tested improvements reached the target.")
        return
    steps, changes, after = fix
    for i, value in changes:
        print(f"  Raise {DRIVER_LABELS[source.names[i]]} from "
              f"{RATING_LABELS[example[i]]} to {RATING_LABELS[value]}.")
    step_label = "step" if steps == 1 else "steps"
    print(f"  Revised estimate {after:,.1f} {unit}, with {steps} rating-scale {step_label}.")


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    project, year, size, effort, defects = map(
        source.names.index, ("idX", "YearX", "Kloc+", *TARGETS)
    )
    records = [row for row in source.rows if "?" not in (row[size], row[effort], row[defects])
               and row[size] > 0]
    # Reuse the rejected proposal from the budget review demo.
    proposal = next(row for row in records if row[project] == 89)
    history = sorted((row for row in records if row[year] < proposal[year]),
                     key=lambda row: (row[year], row[project]))
    budget = size_adjusted_median(history[:INITIAL_HISTORY], effort, size, proposal[size])

    print("No live proposal or team was supplied, so these are NASA93 examples.")
    print("Each step on the rating scale counts equally because implementation costs are unknown.")
    print("The search holds scope and requirements fixed and tests improvements in process, "
          "staff capability, experience, and tool support.")
    print("\nWhat is the smallest change that brings the proposal in line with the budget?")
    before, fix = find_fix(source, history, proposal, size, effort, budget)
    print("  The budget uses the median effort per 1,000 lines from the first "
          f"{INITIAL_HISTORY} earlier projects.")
    report(source, proposal, size, before, fix, budget, "staff-months")

    print("\nWhat is the cheapest change that brings a buggy project in line with our best teams?")
    def defect_rate(row):
        return row[defects] / row[size]

    low_rate, _, high_rate = quantiles(list(map(defect_rate, records)), method="inclusive")
    buggy = (row for row in records if defect_rate(row) >= high_rate)
    for team in sorted(buggy, key=defect_rate, reverse=True):
        history = [row for row in records if row is not team]
        best_rate = quantiles(list(map(defect_rate, history)), method="inclusive")[0]
        limit = best_rate * team[size]
        before, fix = find_fix(source, history, team, size, defects, limit)
        if fix is not None:
            print(f"  Of the worst quarter by defect rate, this is the buggiest project with a qualifying change. "
                  f"It recorded {defect_rate(team):.2f} defects per 1,000 lines.")
            print(f"  The target is the best-quarter cutoff of {best_rate:.2f} defects "
                  "per 1,000 lines among the other projects.")
            report(source, team, size, before, fix, limit, "defects")
            break
    else:
        print(f"  No project in the worst quarter had a qualifying change. "
              f"The archive's best-quarter cutoff is {low_rate:.2f} defects per 1,000 lines.")

    print(f"\nEstimates use the median rate from the {NEIGHBORS} closest historical projects, "
          "matched on size and planning ratings. A lower estimate gives Morgan "
          "an option to investigate. Actual savings and defect reductions are unknown.")


if __name__ == "__main__":
    main()
