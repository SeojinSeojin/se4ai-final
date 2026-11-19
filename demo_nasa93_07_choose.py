"""Choose team and process settings from a limited review of NASA project outcomes."""

from collections import defaultdict
from random import Random
from statistics import median

from demo_nasa93_01_remember import DEFECTS, EFFORT, SIZE, read_projects
from demo_nasa93_04_flow import LIMITS, estimate
from demo_nasa93_05_blame import RATINGS

SAMPLE_PER_SETUP = 5
FLIGHT_SIZE = 20  # Thousands of lines of code.
FLIGHT_PEERS = 3
GOALS = (SIZE, EFFORT, DEFECTS)


def describe(setup):
    team, maturity = setup
    return f"{RATINGS[team]} team cohesion and {RATINGS[maturity]} process maturity"


def main():
    projects = list(read_projects())
    Random(93).shuffle(projects)
    groups = defaultdict(list)
    for project in projects:
        setup = project["team"], project["pmat"]
        if None not in setup:
            groups[setup].append(project)

    reviewed = set()

    def outcomes(rows):
        reviewed.update(p["idX"] for p in rows)
        return [p for p in rows if all(p[field] is not None for field in GOALS)]

    general = {}
    for setup, rows in groups.items():
        sample = outcomes(rows[:SAMPLE_PER_SETUP])
        if sample:
            size, effort, defects = (median(p[field] for p in sample) for field in GOALS)
            general[setup] = (-size, effort, defects)

    print("Which team and process setup should we start with?")
    print(f"Reviewed outcomes for {len(reviewed)} of {len(projects)} past projects, "
          f"randomly selecting up to {SAMPLE_PER_SETUP} per setup.")
    if general:
        # Each goal contributes one rank, with ties receiving the same rank.
        def rank(scores):
            return sum(sum(other[i] < score for other in general.values())
                       for i, score in enumerate(scores))

        winner = min(general, key=lambda setup: (rank(general[setup]), setup))
        print(f"Start with {describe(winner)}.")
        print("The choice gives equal weight to delivering more code, using fewer "
              "staff-months and recording fewer defects.")
        for setup, (negative_size, effort, defects) in general.items():
            print(f"  {describe(setup).capitalize()} had sample medians of "
                  f"{-negative_size:g} thousand lines, {effort:,g} staff-months "
                  f"and {defects:,g} defects.")
        if len({team for team, _ in groups}) == 1:
            print("Every recorded setup had the same team cohesion rating, "
                  "so the history only compares process maturity.")
    else:
        print("The reviewed projects have too few complete outcomes to choose a setup.")

    print("\nWhich setup should we use for the new flight project?")
    budget = LIMITS[0]
    print(f"Assume {FLIGHT_SIZE} thousand lines and a cap of {budget:,} staff-months. "
          "Use projects with high or higher required reliability as flight analogues.")
    print(f"For each setup, review up to {FLIGHT_PEERS} closest-sized analogues "
          f"within {FLIGHT_SIZE // 2} thousand lines of the proposed size.")
    before_flight = len(reviewed)
    affordable = []
    for setup, rows in groups.items():
        nearby = sorted(
            (p for p in rows if p["rely"] in ("h", "vh", "xh") and p[SIZE] is not None
             and abs(p[SIZE] - FLIGHT_SIZE) <= FLIGHT_SIZE / 2),
            key=lambda p: abs(p[SIZE] - FLIGHT_SIZE),
        )
        peers = outcomes(nearby[:FLIGHT_PEERS])
        if not peers:
            continue
        (effort, worst_effort), (defects, _) = estimate(
            [(p["idX"], p) for p in peers], FLIGHT_SIZE
        )
        over = sum(p[EFFORT] > budget for p in peers)
        print(f"  {describe(setup).capitalize()} had medians of {effort:,g} staff-months "
              f"and {defects:,g} defects. {over} of {len(peers)} exceeded the cap "
              f"(highest effort {worst_effort:,g}).")
        if effort <= budget:
            affordable.append((defects, effort, setup))

    if affordable:
        _, _, setup = min(affordable)
        print(f"Take {describe(setup)} forward for estimation. It had the fewest "
              "median defects among setups whose median effort fit the cap.")
    else:
        print("No setup with comparable outcomes had median effort within the cap.")
    print(f"The flight comparison used {len(reviewed) - before_flight} additional outcome lookups.")
    print("These are small historical samples. The records neither verify flight status "
          "nor show which defects reached shipment. Use the choice as a planning "
          "starting point and verify the budget and flight assurance case before sign-off.")


if __name__ == "__main__":
    main()
