"""Choose historical setups for general and high-reliability software projects."""

from collections import defaultdict
from random import Random
from statistics import mean, median, quantiles

from demo_marketing_01_remember import percentile
from demo_nasa93_01_remember import read_projects
from demo_nasa93_04_flow import SEED, TARGETS, usable
from demo_nasa93_05_blame import LEVELS

SETUP = ("team", "pmat", "tool")


def summaries(projects, measure):
    groups = defaultdict(list)
    for row in projects:
        if usable(row) and all(row[key] in LEVELS for key in SETUP):
            groups[tuple(row[key] for key in SETUP)].append(measure(row))
    return [
        (setup, tuple(map(median, zip(*results))), len(results))
        for setup, results in groups.items()
    ]


def describe(setup):
    team, process, tools = (LEVELS[rating] for rating in setup)
    return f"{team.capitalize()} team cohesion, {process} process maturity, {tools} use of software tools"


def per_kloc(row):
    return tuple(row[target] / row["Kloc"] for target in TARGETS)


def main():
    projects = list(read_projects())
    Random(42).shuffle(projects)
    sample = projects[:SEED]
    flight = [row for row in projects if row["rely"] == "vh"]
    reviewed = {row["record"] for row in sample + flight}
    print(f"Used outcomes from {len(reviewed)} of {len(projects)} project files across both decisions.")
    print("Defect counts in this archive are estimates of expected bugs.")

    print("\nWhich setup had the best overall results?")
    candidates = [entry for entry in summaries(
        sample, lambda row: (-row["Kloc"], row["Effort"], row["Defects"])
    ) if entry[2] >= 2]
    print(f"Used a random sample of {len(sample)} files and required two projects per setup.")
    if candidates:
        distributions = [sorted(values) for values in zip(*(entry[1] for entry in candidates))]
        setup, (size, effort, defects), count = min(
            candidates,
            key=lambda entry: (
                mean(percentile(value, ordered)
                     for value, ordered in zip(entry[1], distributions)),
                -entry[2],
            ),
        )
        print(f"  {describe(setup)}.")
        print("  Ranked setups equally on more code delivered, less effort, and fewer expected bugs.")
        print(f"  Median results across {count} projects were {-size:g} thousand lines of code,"
              f" {effort:,.1f} staff-months, and {defects:,.0f} expected bugs.")
    else:
        print("  Too few comparable projects to pick a setup.")

    print("\nWhich setup should we budget for on the new flight project?")
    print(f"  Used the {len(flight)} projects with very high required reliability as flight analogs.")
    rates = [per_kloc(row)[0] for row in flight if usable(row)]
    if len(rates) < 2:
        print("  Too few usable analogs to set a budget ceiling.")
        return

    budget = quantiles(rates, n=3)[1]
    print(f"  With no budget or code size specified, used {budget:,.1f} staff-months per"
          " thousand lines as the ceiling, the cutoff for the most expensive third of those projects.")
    affordable = [entry for entry in summaries(flight, per_kloc) if entry[1][0] <= budget]
    if affordable:
        setup, (effort, defects), count = min(
            affordable, key=lambda entry: (entry[1][1], entry[1][0], -entry[2])
        )
        print(f"  {describe(setup)}.")
        support = "one project" if count == 1 else f"{count} projects"
        print(f"  Lowest median expected bug rate within the ceiling, based on {support}"
              " with this setup.")
        print(f"  The historical rates were {effort:,.1f} staff-months and"
              f" {defects:,.1f} expected bugs per thousand lines.")
        print("  Use this as a planning estimate. The historical comparison cannot establish flight safety.")
    else:
        print("  No evaluated setup fit the budget ceiling.")


if __name__ == "__main__":
    main()
