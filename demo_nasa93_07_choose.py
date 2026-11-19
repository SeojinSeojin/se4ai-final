"""Choose NASA93 setups with a limited number of historical outcome lookups."""

from pathlib import Path
from random import seed
from statistics import median

import ezr
from demo_nasa93_01_remember import RATINGS
from demo_nasa93_05_blame import LABELS


SETUP = ("team", "pmat", "acap", "pcap", "pcon", "apex", "tool", "site")
GENERAL_LOOKUPS = 12
FLIGHT_LOOKUPS = 6
FLIGHT_SIZE = 25  # thousand lines of code for this illustrative proposal


def describe(project):
    for field in SETUP:
        rating = project[field]
        print(f"  {LABELS[field]} — {RATINGS.get(rating, rating)}")


def main():
    source = ezr.csv(str(Path(__file__).with_name("data") / "nasa93dem.csv"))
    names = next(source)
    projects = {row[0]: dict(zip(names, row)) for row in source}
    goals = ("Kloc+", "Effort-", "Defects-")
    eligible = [p for p in projects.values()
                if all(p[goal] != "?" for goal in goals) and p[goals[0]] > 0]
    looked_up = {}

    def sample(candidates, outcomes, metrics, cap):
        pool = ezr.Tbl([["idX", *SETUP, *outcomes],
                       *([p["idX"], *(p[field] for field in SETUP), *(["?"] * len(outcomes))]
                         for p in candidates)])

        def lookup(row):
            project = looked_up.setdefault(row[0], projects[row[0]])
            return [*row[:1 + len(SETUP)], *metrics(project)]

        return ezr.clone(pool, ezr.acquire(pool, cap=cap, label=lookup))

    seed(42)
    general = sample(eligible, goals, lambda p: [p[g] for g in goals], GENERAL_LOOKUPS)
    best = min(general.rows, key=lambda row: ezr.ydist(general, row))
    size, effort, defects = best[-3:]

    def flight_estimates(project):
        size, effort, defects = (project[g] for g in goals)
        return effort * FLIGHT_SIZE / size, defects * FLIGHT_SIZE / size

    high_reliability = [p for p in eligible if p["rely"] == "vh"]
    flight = sample(high_reliability, ("Effort-", "Defects-"), flight_estimates, FLIGHT_LOOKUPS)
    budget = median(row[-2] for row in flight.rows)
    affordable = [row for row in flight.rows if row[-2] <= budget]
    safest = min(affordable, key=lambda row: (row[-1], row[-2]))

    print(f"Opened outcomes for {len(looked_up)} of {len(projects)} project files. "
          f"The general search used {len(general.rows)} records and the flight search used "
          f"{len(flight.rows)} of {len(high_reliability)} with very high required reliability.")
    print("Each search starts with random lookups, then favors setups that resemble "
          "the better results already found. Shared files count once.")

    print(f"\nBest overall setup found — project {best[0]}")
    print("The search gives equal weight to delivering more code, using fewer staff-months, "
          "and recording fewer defects, after putting the three measures on a common scale.")
    describe(projects[best[0]])
    print(f"  Recorded {size:g} thousand lines, {effort:,.1f} staff-months, "
          f"and {defects:,.0f} defects.")

    print(f"\nFewest projected defects within the flight budget — project {safest[0]}")
    print(f"For an illustrative {FLIGHT_SIZE:,},000-line project, the planning ceiling is "
          f"{budget:,.1f} staff-months, the median estimate from the sampled very-high-reliability "
          "projects. Each estimate scales a past project's effort and defects by code size.")
    describe(projects[safest[0]])
    print(f"  Projected {safest[-1]:,.0f} recorded defects at {safest[-2]:,.1f} staff-months. "
          f"This is the lowest defect estimate among {len(affordable)} sampled projects "
          "within the ceiling.")
    print("Each setup is backed by its historical example. Very high required reliability "
          "is a proxy for flight work. The records establish neither flight safety nor "
          "the effect of adopting the setup.")


if __name__ == "__main__":
    main()
