"""Explain a NASA93 budget estimate and show the precedents for rejection."""

from pathlib import Path
from statistics import median

import ezr
from demo_nasa93_02_guess import closest_customers
from demo_nasa93_04_flow import INITIAL_HISTORY, REJECT_MARGIN, TARGETS, advice
from demo_nasa93_05_blame import DRIVER_LABELS, RATING_LABELS


def size_adjusted_median(rows, outcome, size, planned_size):
    return planned_size * median(row[outcome] / row[size] for row in rows)


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    project, year, size, effort, defects = (
        source.names.index(name) for name in ("idX", "YearX", "Kloc+", *TARGETS)
    )
    records = sorted(
        (row for row in source.rows if "?" not in (row[year], row[size]) and row[size] > 0),
        key=lambda row: (row[year], row[project]),
    )
    for proposal in records:
        history = [
            row for row in records
            if row[year] < proposal[year] and "?" not in (row[effort], row[defects])
        ]
        if len(history) < INITIAL_HISTORY:
            continue
        inputs = {col.txt for col in source.x if proposal[col.at] != "?"}
        inputs.add("Kloc+")

        def peers(fields):
            return closest_customers(source.names, history, proposal, fields, TARGETS)[2]

        neighbors = peers(inputs)
        estimates = tuple(
            size_adjusted_median(neighbors, i, size, proposal[size]) for i in (effort, defects)
        )
        rates = tuple(
            median(row[i] / row[size] for row in history[:INITIAL_HISTORY])
            for i in (effort, defects)
        )
        action, _ = advice(estimates, proposal[size], rates)
        benchmarks = tuple(rate * proposal[size] for rate in rates)
        if action == "Reject" and estimates[0] > REJECT_MARGIN * benchmarks[0]:
            break
    else:
        print("No replayed proposal exceeded the effort cutoff with enough earlier records.")
        return

    print(f"Budget review for NASA93 project {proposal[project]} ({proposal[year]})")
    print(f"This replay treats {proposal[size]:g} thousand recorded lines as the planned size.")
    print("The estimate uses only earlier projects and matches on size and known planning ratings.")
    print()
    print("Why do we expect high effort?")
    print(f"  We use the median effort per thousand lines from the {len(neighbors)} closest")
    print(f"  projects. At the proposed size, that comes to {estimates[0]:,.1f} staff-months.")
    over = (estimates[0] / benchmarks[0] - 1) * 100
    print(f"  That's {over:.0f}% above the {benchmarks[0]:,.1f} staff-month benchmark "
          "for this size.")
    print(f"  The benchmark uses the median effort per thousand lines from the first "
          f"{INITIAL_HISTORY} earlier projects with recorded results.")
    effects = []
    for col in source.x:
        if col.txt in inputs:
            without = size_adjusted_median(
                peers(inputs - {col.txt}), effort, size, proposal[size]
            )
            if without < estimates[0]:
                effects.append((without, col))
    if effects:
        print("  These proposal ratings raised the estimate the most when used to select peers.")
        for without, col in sorted(effects, key=lambda effect: effect[0])[:3]:
            rating = RATING_LABELS.get(proposal[col.at], proposal[col.at])
            print(f"    The proposal rated {DRIVER_LABELS[col.txt]} as {rating}. "
                  f"Ignoring that rating drops the estimate to {without:,.1f} staff-months.")
        print("  These comparisons explain the estimate through changes in which projects match.")

    print()
    print("Should we reject this proposal, and how did the closest projects turn out?")
    print(f"  Reject as submitted. The effort estimate exceeds the demo's "
          f"{REJECT_MARGIN - 1:.0%} margin above the benchmark.")
    print(f"  At the proposed size, the same peers suggest {estimates[1]:,.0f} defects. "
          f"The benchmark is {benchmarks[1]:,.0f}.")
    print("  Closest five projects, in order of similarity, with actual results")
    print(f"  {'Project ID':>10} {'Year':>6} {'1,000 lines':>12} {'Staff-months':>14} {'Defects':>10}")
    for row in neighbors[:5]:
        print(f"  {row[project]:>10} {row[year]:>6} {row[size]:>12,.2f} "
              f"{row[effort]:>14,.1f} {row[defects]:>10,}")


if __name__ == "__main__":
    main()
