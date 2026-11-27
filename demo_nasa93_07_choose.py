"""Compare historical team and process setups with a limited file review."""

from collections import defaultdict
from random import Random
from statistics import median

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, GOALS, SIZE, load_customers
from demo_nasa93_05_blame import LEVELS
from demo_nasa93_06_justify import rating


FILES_PER_SETUP = 3


def setup_name(setup):
    team, process = setup
    return f"{LEVELS.get(team, team)} team cohesion, {LEVELS.get(process, process)} process maturity"


def show_general(groups, projects):
    print("\n1. Which setup had the best overall results?")
    print(f"We sampled up to {FILES_PER_SETUP} project files per setup and compared typical")
    print("delivery size, staffing and defects. Each measure gets equal weight after")
    print("scaling across setups. More delivered code, less effort and fewer bugs score better.")
    results = []
    for setup, indices in groups.items():
        complete = [projects[i] for i in indices
                    if all(projects[i][goal] is not None for goal in GOALS)]
        if complete:
            results.append((setup, len(complete),
                            tuple(median(row[goal] for row in complete) for goal in GOALS)))
    if not results:
        print("No sampled project had all three results recorded.")
        return
    bounds = [(min(values), max(values)) for values in zip(*(entry[2] for entry in results))]

    def gap(entry):
        return sum(
            ((value - (high if goal.endswith("+") else low)) / (high - low)) ** 2
            for goal, value, (low, high) in zip(GOALS, entry[2], bounds) if high > low
        )

    ranked = sorted(results, key=gap)
    print(f"Start with {setup_name(ranked[0][0])}, the strongest setup in this sample.")
    for setup, count, (size, effort, bugs) in ranked:
        print(f"  {setup_name(setup)} ({count} reviewed): "
              f"{size:,.1f} thousand lines, {effort:,.1f} staff-months, {bugs:,.1f} bugs.")
    print("Team cohesion has the same rating across all listed setups.")


def show_flight(groups, projects):
    print("\n2. Which setup should Morgan consider for a failure-intolerant flight project?")
    print("The catalog has no flight label. We use projects rated very high or extra high")
    print("for required reliability as the closest available comparison.")
    rates = defaultdict(list)
    for setup, indices in groups.items():
        for i in indices:
            row = projects[i]
            size = row[SIZE]
            if size and size > 0 and None not in (row[EFFORT], row[DEFECTS]):
                rates[setup].append((row[EFFORT] / size, row[DEFECTS] / size))
    if not rates:
        print("No comparable project had size, effort and defects recorded.")
        return
    cap = median(effort for values in rates.values() for effort, _ in values)
    estimates = [(setup, len(values), *map(median, zip(*values)))
                 for setup, values in rates.items()]
    print(f"With no approved budget supplied, use {cap:.2f} staff-months per thousand")
    print("lines as the spending limit, the median across those projects. Comparing at")
    print("the same size, choose the fewest typical bugs among setups within that limit.")
    for setup, count, effort, bugs in sorted(estimates, key=lambda entry: entry[3]):
        print(f"  {setup_name(setup)} ({count} reviewed): "
              f"{effort:.2f} staff-months and {bugs:.2f} bugs per thousand lines.")
    affordable = [entry for entry in estimates if entry[2] <= cap]
    if not affordable:
        print("No setup meets the spending limit.")
        return
    setup, count, effort, bugs = min(affordable, key=lambda entry: (entry[3], entry[2]))
    print(f"First choice for review: {setup_name(setup)}.")
    print(f"The historical estimate is {effort:.2f} staff-months and {bugs:.2f} recorded")
    print("bugs per thousand planned lines.")
    if count == 1:
        print("That estimate comes from one project. Get independent cost and safety evidence")
        print("before using it to sign off on flight software.")


def main():
    projects = load_customers(DATA)
    catalog = defaultdict(list)
    flight = defaultdict(list)
    for i, row in enumerate(projects):
        setup = rating(row, "team"), rating(row, "pmat")
        if None in setup:
            continue
        catalog[setup].append(i)
        if rating(row, "rely") in {"vh", "xh"}:
            flight[setup].append(i)

    random = Random(42)
    sample = {setup: random.sample(indices, min(FILES_PER_SETUP, len(indices)))
              for setup, indices in sorted(catalog.items())}
    files = {i for groups in (sample, flight) for indices in groups.values() for i in indices}
    print(f"Project-file review replay: used outcomes from {len(files)} of {len(projects)} files.")
    print("Setup and reliability ratings are treated as catalog entries. Shared files count once.")
    show_general(sample, projects)
    show_flight(flight, projects)


if __name__ == "__main__":
    main()
