"""Compare NASA team and process setups with a limited archive review."""

from collections import defaultdict
from functools import lru_cache
from random import Random
from statistics import median

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, customers
from demo_nasa93_02_guess import PLANNED_KLOC
from demo_nasa93_03_certify import per_kloc
from demo_nasa93_05_blame import RATINGS

FILES_PER_SETUP = 4
FLIGHT_RATING = "vh"


def rating(row, name):
    return (row[name] or "").strip()


def describe(setup):
    cohesion, maturity = setup
    return f"{RATINGS[cohesion]} team cohesion and {RATINGS[maturity]} process maturity"


def compare_setups(groups, look_up):
    results = {}
    for setup, lines in groups.items():
        cases = [result for line in lines if (result := look_up(line)) is not None]
        if cases:
            results[setup] = (len(cases), *map(median, zip(*cases)))
    return results


def main():
    archive = dict(customers(DATA))
    general, flight = defaultdict(list), defaultdict(list)
    for line, row in archive.items():
        setup = tuple(rating(row, name) for name in ("team", "pmat"))
        if any(value not in RATINGS for value in setup):
            continue
        general[setup].append(line)
        if all(rating(row, name) == FLIGHT_RATING for name in ("rely", "cplx")):
            flight[setup].append(line)

    @lru_cache(maxsize=None)
    def look_up(line):
        row = archive[line]
        effort = per_kloc(row, EFFORT)
        defects = per_kloc(row, DEFECTS)
        if effort is not None and defects is not None:
            return row[SIZE], effort, defects
        return None

    rng = Random(42)
    sampled = {setup: rng.sample(lines, min(FILES_PER_SETUP, len(lines)))
               for setup, lines in sorted(general.items())}
    overall = compare_setups(sampled, look_up)
    strict = compare_setups(flight, look_up)
    print(f"NASA software choices for Morgan | {look_up.cache_info().currsize} of "
          f"{len(archive)} project files checked in this replay.")
    print("Team and process ratings guided file selection. The review shared any overlapping files.")
    print("\n1. Best overall setup in the small archive sample")
    print(f"We randomly checked up to {FILES_PER_SETUP} files per setup and gave equal weight")
    print("to ranks for more delivered code, less effort per 1,000 lines and fewer bugs per 1,000 lines.")
    if overall:
        goals = {setup: (size, -effort, -bugs)
                 for setup, (_, size, effort, bugs) in overall.items()}
        scores = {
            setup: sum(value > peer for values in goals.values()
                       for value, peer in zip(result, values))
            for setup, result in goals.items()
        }
        best = max(scores.values())
        for setup, (count, size, effort, bugs) in overall.items():
            leader = "Top-ranked: " if scores[setup] == best else ""
            print(f"  {leader}{describe(setup).capitalize()} ({count} projects). "
                  f"Typical results were {size:g} thousand lines, {effort:.1f} staff-months "
                  f"and {bugs:.1f} bugs per 1,000 lines.")
        if len({cohesion for cohesion, _ in overall}) == 1:
            print("All sampled teams had the same cohesion rating, so the comparison ranks maturity.")
    else:
        print("No setup had complete results in the sample.")

    print("\n2. Fewest defects within the flight project's planning budget")
    print(f"Assume {PLANNED_KLOC:,},000 planned lines and very high complexity. We used projects")
    print("with very high required reliability and complexity as flight analogues.")
    rates = [result[1] for lines in flight.values() for line in lines
             if (result := look_up(line)) is not None]
    if not rates:
        print("No comparable projects had complete results for setting a budget.")
        return

    limit = median(rates)
    print(f"With no approved budget in the archive, use {limit * PLANNED_KLOC:,.0f} staff-months "
          "as the planning cap.")
    print("The cap uses the typical effort per 1,000 lines across these analogues.")
    affordable = [(bugs, effort, setup) for setup, (_, _, effort, bugs) in strict.items()
                  if effort <= limit]
    for setup, (count, _, effort, bugs) in sorted(strict.items()):
        print(f"  {describe(setup).capitalize()} | Files with results: {count} | "
              f"Projected effort {effort * PLANNED_KLOC:,.0f} staff-months, "
              f"projected defects {bugs * PLANNED_KLOC:,.0f}.")
    if overall.keys() - strict.keys():
        print("Some setups had no comparable flight results.")
    if affordable:
        _, _, setup = min(affordable)
        print(f"Choose {describe(setup)}. It has the lowest projected bug count within the cap.")
    else:
        print("No setup met the planning cap.")
    print("These estimates scale historical median rates to the planned size. The small samples")
    print("show associations between setup and results. Flight approval needs project-specific evidence.")


if __name__ == "__main__":
    main()
