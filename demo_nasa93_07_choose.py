"""Choose a team and process setup from NASA93 project outcomes."""

from collections import defaultdict
from random import Random
from statistics import median

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, percentiles, read_customers
from demo_nasa93_04_flow import complete, estimates
from demo_nasa93_05_blame import RATINGS


FILES_PER_SETUP = 3
FLIGHT_SIZE = 200
EFFORT_CAP = 500
HIGH_RELIABILITY = {"h", "vh", "xh"}


def setup_name(setup):
    cohesion, maturity = setup
    return f"{RATINGS[cohesion]} team cohesion and {RATINGS[maturity]} process maturity"


def choose_general(groups, total):
    print("1. Which setup looks best with a small file review?")
    rng = Random(42)
    samples = {
        setup: rng.sample(rows, FILES_PER_SETUP)
        for setup, rows in sorted(groups.items()) if len(rows) >= FILES_PER_SETUP
    }
    if not samples:
        print("No setup has enough completed projects for the comparison.")
        return

    outcomes = {
        setup: tuple(median(row[field] for row in rows) for field in (SIZE, EFFORT, DEFECTS))
        for setup, rows in samples.items()
    }
    size_rank, effort_rank, defect_rank = map(percentiles, zip(*outcomes.values()))

    def score(setup):
        size, effort, defects = outcomes[setup]
        return size_rank[size] + (1 - effort_rank[effort]) + (1 - defect_rank[defects])

    best = max(samples, key=score)
    print(f"Start with {setup_name(best)}.")
    print(f"The simulated review used {sum(map(len, samples.values()))} of {total} project "
          f"files, taking {FILES_PER_SETUP} at random per setup with enough records.")
    print("We ranked the sample medians and gave equal weight to more delivered code, "
          "less staff time and fewer defects.")
    for setup in sorted(samples, key=score, reverse=True):
        size, effort, defects = outcomes[setup]
        print(f"  {setup_name(setup)} — {size:g} thousand lines, "
              f"{effort:,.1f} staff-months, {defects:,.0f} defects.")
    print("This small review gives a starting choice. The rankings can change with a new sample.")


def choose_flight(groups):
    print("\n2. Which setup gives the fewest defects within the flight budget?")
    print(f"Assume {FLIGHT_SIZE:,} thousand lines and a hard cap of {EFFORT_CAP:,} staff-months, "
          "as in the earlier proposal. Use projects rated high or above for required "
          "reliability and within a factor of two of the proposed size as flight analogs.")

    candidates = []
    for setup, rows in sorted(groups.items()):
        peers = [row for row in rows if row["rely"] in HIGH_RELIABILITY
                 and FLIGHT_SIZE / 2 <= row[SIZE] <= FLIGHT_SIZE * 2]
        if len(peers) >= FILES_PER_SETUP:
            effort, defects = estimates(FLIGHT_SIZE, peers)
            candidates.append((defects, effort, setup))
            print(f"  {setup_name(setup)} — {len(peers)} comparable projects, "
                  f"estimated {effort:,.1f} staff-months and {defects:,.0f} defects.")

    feasible = [candidate for candidate in candidates if candidate[1] <= EFFORT_CAP]
    if feasible:
        defects, effort, setup = min(feasible)
        print(f"Choose {setup_name(setup)}. It has the lowest estimated defect count "
              f"among setups within budget ({defects:,.0f} defects, {effort:,.1f} staff-months).")
    elif candidates:
        defects, effort, setup = min(candidates)
        print(f"Hold budget sign-off. Every estimated setup exceeds {EFFORT_CAP:,} staff-months.")
        print(f"The lowest-defect estimate is {setup_name(setup)}, at {defects:,.0f} defects "
              f"and {effort - EFFORT_CAP:,.1f} staff-months over budget.")
    else:
        print("Hold budget sign-off. There are too few comparable projects to estimate a setup.")
    print("These are historical medians. The reliability rating describes the requirement, "
          "and the records do not identify flight projects.")


def main():
    projects = read_customers(DATA)
    groups = defaultdict(list)
    for _, row in projects:
        setup = (row["team"], row["pmat"])
        if all(rating in RATINGS for rating in setup) and complete(row):
            groups[setup].append(row)
    choose_general(groups, len(projects))
    choose_flight(groups)


if __name__ == "__main__":
    main()
