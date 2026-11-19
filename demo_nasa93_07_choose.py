"""Choose NASA93 setups with a limited historical outcome lookup budget."""

from itertools import chain
from pathlib import Path
from random import seed

import ezr
from demo_nasa93_01_remember import RATINGS
from demo_nasa93_04_flow import LIMITS, TARGETS
from demo_nasa93_05_blame import LABELS


LOOKUP_BUDGET = 12
FLIGHT_SIZE_RANGE = (20, 30)
SETUP = ("team", "pmat", "acap", "pcap", "tool", "site", "sced")


def show_setup(names, row):
    print("Use this historical setup as a starting point.")
    for trait in SETUP:
        rating = row[names.index(trait)]
        print(f"  {LABELS[trait].capitalize()} — {RATINGS.get(rating, rating)}")
    size, effort, defects = (row[names.index(key)] for key in ("Kloc+", *TARGETS))
    print(f"  Project {row[names.index('idX')]} delivered {size:,.1f} thousand lines "
          f"using {effort:,.1f} staff-months, with {defects:,} estimated defects.")


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    source = ezr.csv(str(path))
    names = next(source)
    size, effort, defects, reliability = map(
        names.index, ("Kloc+", *TARGETS, "rely")
    )
    goals = (size, effort, defects)
    history = {}
    for row in source:
        # Treat outcome availability and code scope as catalog information.
        if any(row[index] == "?" for index in goals):
            continue
        masked = row.copy()
        for index in goals:
            masked[index] = "?"
        history[id(masked)] = (masked, row)

    checked = {}

    def lookup(masked):
        key = id(masked)
        if key not in checked:
            checked[key] = history[key][1]
        return checked[key]

    pool = ezr.Tbl(chain([names], (masked for masked, _ in history.values())))
    print("Which setup gives the best balance with a small file search?")
    if len(pool.rows) < ezr.the.Start:
        print("Too few complete projects to run the search.")
        return

    seed(93)
    reviewed = ezr.clone(pool, ezr.acquire(pool, LOOKUP_BUDGET, lookup))
    best = min(reviewed.rows, key=lambda row: ezr.ydist(reviewed, row))
    print(f"This replay looked up outcomes for {len(checked)} of {len(pool.rows)} "
          "complete projects, counting one file per project. "
          "After a random start, the search favored setups resembling better results. "
          "The pick balances more software, fewer staff-months and fewer estimated "
          "defects with equal weight after scaling. It was the best of the projects reviewed.")
    show_setup(names, best)

    print("\nWhich setup has the fewest estimated defects within the flight budget?")
    low, high = FLIGHT_SIZE_RANGE
    budget = LIMITS[0]
    print(f"Assume a flight project of about {(low + high) // 2} thousand lines "
          f"and a cap of {budget:,} staff-months, as in the earlier budget demo. "
          "Use high or very high required reliability as a proxy for flight-critical work.")
    before = len(checked)
    flight = [
        lookup(masked) for masked, row in history.values()
        if low <= row[size] <= high and masked[reliability] in {"h", "vh"}
    ]
    print(f"Compared all {len(flight)} catalog matches between {low} and {high} "
          f"thousand lines. This took {len(checked) - before} additional file lookups, "
          f"for {len(checked)} in total.")
    feasible = [row for row in flight if row[effort] <= budget]
    if feasible:
        best = min(feasible, key=lambda row: (row[defects], row[effort]))
        print(f"Of the {len(feasible)} matches within the cap, this one had the "
              "fewest estimated defects.")
        show_setup(names, best)
    else:
        print("No matching project came in within the staff-month cap.")
    print("NASA93 defect counts are expert estimates. These historical examples "
          "provide a planning benchmark. Flight assurance and budget sign-off "
          "require evidence from the new project.")


if __name__ == "__main__":
    main()
