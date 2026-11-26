"""Recommend NASA93 team and process setups with a limited outcomes lookup."""

import csv
from collections import defaultdict
from random import Random
from statistics import median

from demo_marketing_01_remember import number
from demo_nasa93_01_remember import DATA
from demo_nasa93_02_guess import similar_projects
from demo_nasa93_04_flow import estimates
from demo_nasa93_05_blame import LEVELS, RATINGS


SETUP_FIELDS = ("team", "pmat", "acap", "pcap", "tool", "sced")
LOOKUPS = 20
FLIGHT_SIZE = 70
FLIGHT_COMPLEXITY = "vh"
FLIGHT_BUDGET = 2000


def numeric(value):
    return None if value in {"", "?"} else float(value)


def describe(setup):
    for field, level in zip(SETUP_FIELDS, setup):
        label = RATINGS.get(field, "Team cohesion")
        rating = "compressed" if field == "sced" and level == "l" else LEVELS[level]
        print(f"  {label} rated {rating}.")


def summarize(records, setups, flight_size=None):
    groups = defaultdict(list)
    for record in records:
        line, size, effort, defects, complexity = record
        if flight_size is not None:
            effort, defects = effort * flight_size / size, defects * flight_size / size
        groups[setups[line]].append((line, size, effort, defects, complexity))
    return [
        (setup, median(row[1] for row in group), *estimates(group), group)
        for setup, group in groups.items()
    ]


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        setups, flight_candidates = {}, []
        for line, row in enumerate(reader, start=2):
            setup = tuple(row[field].strip() for field in SETUP_FIELDS)
            size = numeric(row["Kloc+"].strip())
            if size is None or size <= 0 or any(level not in LEVELS for level in setup):
                continue
            setups[line] = setup
            if row["rely"].strip() == "vh":
                # Placeholders let the existing peer selector work before outcomes are acquired.
                flight_candidates.append((line, size, 0, 0, row["cplx"].strip()))
        general = set(Random(42).sample(list(setups), min(LOOKUPS, len(setups))))
        flight = {row[0] for row in similar_projects(
            FLIGHT_SIZE, FLIGHT_COMPLEXITY, flight_candidates
        )}

        source.seek(0)
        records = []
        for line, row in enumerate(csv.DictReader(source), start=2):
            if line in general or line in flight:
                effort = numeric(row["Effort-"].strip())
                defects = number(row, "Defects-")
                if effort is not None and defects is not None:
                    records.append((line, float(row["Kloc+"]), effort, defects,
                                    row["cplx"].strip()))

    print(f"Opened effort and defect results for {len(general | flight)} of "
          f"{len(setups)} eligible projects. The general review used a fixed random "
          f"sample of {len(general)}, and the flight review selected {len(flight)} close "
          "matches before looking up their results.")

    print("\n1. Which setup had the best overall results?")
    options = [option for option in summarize(
        (row for row in records if row[0] in general), setups
    ) if len(option[-1]) >= 2]
    if options:
        # Score how many setups each option beats on each of the three objectives.
        def score(option):
            _, size, effort, defects, group = option
            wins = sum((size > s) + (effort < e) + (defects < d)
                       for _, s, e, d, _ in options)
            return wins, len(group), -effort, -defects

        setup, size, effort, defects, group = max(options, key=score)
        print("Start with this setup.")
        describe(setup)
        print(f"Its {len(group)} sampled projects had medians of {size:g} thousand lines, "
              f"{effort:,.1f} staff-months and {defects:,.0f} recorded defects.")
        print(f"Compared {len(options)} setups with at least two complete results. "
              "Delivering more code, using less staff time and recording fewer defects "
              "each counted equally.")
    else:
        print("The sample had too few complete results per setup to recommend one.")

    print("\n2. Which setup should a critical flight project budget for?")
    print(f"Example assumes {FLIGHT_SIZE} thousand lines, "
          f"{LEVELS[FLIGHT_COMPLEXITY]} complexity and a {FLIGHT_BUDGET:,} staff-month cap.")
    print("The comparison uses the closest project sizes at that complexity with "
          "very high required reliability, used here as a proxy for critical flight work.")
    options = summarize((row for row in records if row[0] in flight), setups, FLIGHT_SIZE)
    affordable = [option for option in options if option[2] <= FLIGHT_BUDGET]
    if affordable:
        setup, _, effort, defects, group = min(
            affordable, key=lambda option: (option[3], option[2], -len(option[-1]))
        )
        print("Use this setup as the planning baseline.")
        describe(setup)
        within = sum(row[2] <= FLIGHT_BUDGET for row in group)
        print(f"Lowest median defects among {len(affordable)} of {len(options)} setups "
              f"whose median effort fit the cap. The estimate is {defects:,.0f} recorded "
              f"defects and {effort:,.0f} staff-months.")
        print(f"At the planned size, {within} of its {len(group)} comparable projects "
              "would fit the budget after scaling.")
    else:
        print("No sampled flight comparison setup had a median effort within the cap.")
    print("Flight estimates scale each comparable project's effort and defects in "
          "proportion to code size. These historical comparisons give a planning "
          "baseline. They cannot establish that the setup caused the results or "
          "guarantee the new project's cost or defect count.")


if __name__ == "__main__":
    main()
