"""Compare historical NASA93 setups with a limited project-file review."""

import csv
import random
from collections import defaultdict
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SETUP = ("team", "pmat", "tool")
GOALS = ("Kloc+", "Effort-", "Defects-")
FLIGHT_BUDGET = 300
RATINGS = {"vl": "very low", "l": "low", "n": "nominal", "h": "high",
           "vh": "very high", "xh": "extra high"}


def value(name, cell):
    cell = cell.strip()
    if cell in ("", "?"):
        return None
    return float(cell) if name[0].isupper() else cell


def read_index():
    index, sealed = {}, {}
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source, skipinitialspace=True)
        for row in reader:
            fields = {name: cell for name, cell in row.items() if not name.endswith("X")}
            source_line = reader.line_num
            sealed[source_line] = tuple(fields.pop(name) for name in GOALS)
            index[source_line] = {name: value(name, cell) for name, cell in fields.items()}
    return index, sealed


def describe(setup):
    cohesion, maturity, tools = (RATINGS.get(rating, rating) for rating in setup)
    return f"{cohesion} team cohesion, {maturity} process maturity, {tools} tool support"


def summarize(outcomes):
    return tuple(median(column) for column in zip(*outcomes))


def results_line(outcomes):
    size, effort, defects = summarize(outcomes)
    return (f"Median across {len(outcomes)} projects: {size:,.1f} thousand lines of code, "
            f"{effort:,.1f} staff-months, {defects:,.0f} recorded defects.")


def shortlist(groups, review):
    # Give every setup two randomly ordered reviews before spending more on finalists.
    randomizer = random.Random(7)
    samples = {}
    for setup, lines in sorted(groups.items()):
        randomizer.shuffle(lines)
        samples[setup] = review(lines[:2])

    initial = [outcome for sample in samples.values() for outcome in sample]
    if not initial:
        return None, []
    ranges = [(min(column), max(column)) for column in zip(*initial)]

    def score(setup):
        total = 0
        for name, result, (low, high) in zip(GOALS, summarize(samples[setup]), ranges):
            if high > low:
                advantage = result - low if name.endswith("+") else high - result
                total += advantage / (high - low)
        return total

    finalists = sorted((setup for setup in samples if samples[setup]),
                       key=score, reverse=True)[:2]
    for setup in finalists:
        samples[setup].extend(review(groups[setup][2:4]))
    winner = max(finalists, key=score)
    return winner, samples[winner]


def main():
    index, sealed = read_index()
    opened = {}

    def review(lines):
        complete = []
        for line in lines:
            if line not in opened:
                opened[line] = tuple(value(name, cell)
                                     for name, cell in zip(GOALS, sealed[line]))
            if None not in opened[line]:
                complete.append(opened[line])
        return complete

    groups, flight_groups = defaultdict(list), defaultdict(list)
    for line, fields in index.items():
        setup = tuple(fields[name] for name in SETUP)
        if None in setup:
            continue
        groups[setup].append(line)
        if fields["rely"] in {"vh", "xh"}:
            flight_groups[setup].append(line)

    print("1. Best overall setup in a limited historical review")
    winner, outcomes = shortlist(groups, review)
    if winner is None:
        print("The reviewed files contained no complete results.")
    else:
        print(f"Start with {describe(winner)}.")
        print(results_line(outcomes))
    print(f"Opened {len(opened)} of {len(index)} project results. "
          f"Screened {len(groups)} setups and reviewed up to two more files per finalist.")
    print("The ranking gives equal weight to delivering more code, using less effort, "
          "and recording fewer defects, relative to the ranges in the first review.")

    print("\n2. Fewest defects within the flight project's budget")
    print(f"Assumed cap: {FLIGHT_BUDGET} staff-months. "
          "Projects requiring very high or extra high reliability serve as flight analogs.")
    before_flight = len(opened)
    eligible = {}
    within_budget = []
    for setup, lines in sorted(flight_groups.items()):
        outcomes = review(lines)
        within_budget.extend((setup, outcome) for outcome in outcomes
                             if outcome[1] <= FLIGHT_BUDGET)
        if len(outcomes) >= 2 and max(effort for _, effort, _ in outcomes) <= FLIGHT_BUDGET:
            eligible[setup] = outcomes
    if eligible:
        def flight_rank(setup):
            _, effort, defects = summarize(eligible[setup])
            return defects, effort

        winner = min(eligible, key=flight_rank)
        outcomes = eligible[winner]
        print(f"Choose {describe(winner)} for the lowest median defects among qualifying setups.")
        print(results_line(outcomes))
        print(f"The highest observed effort for this setup was "
              f"{max(effort for _, effort, _ in outcomes):,.1f} staff-months.")
    else:
        print("No setup had enough consistent evidence for budget sign-off.")
        if within_budget:
            candidate, outcome = min(within_budget, key=lambda item: (item[1][2], item[1][1]))
            size, effort, defects = outcome
            print(f"Investigate {describe(candidate)} first.")
            print(f"Its best under-budget analog recorded {defects:,.0f} defects at "
                  f"{effort:,.1f} staff-months for {size:,.2f} thousand lines of code.")
            other_efforts = [effort for _, effort, _ in review(flight_groups[candidate])
                             if effort > FLIGHT_BUDGET]
            if other_efforts:
                print(f"The same setup also reached {max(other_efforts):,.1f} staff-months "
                      "on a reliability analog.")
    print("To qualify, a setup needed two complete analogs and every complete analog "
          "had to come in at or below the cap.")
    print(f"Opened {len(opened) - before_flight} additional project results for flight, "
          f"bringing the total to {len(opened)} of {len(index)}.")
    print("A file review is one project outcome lookup in the CSV.")
    print("These are historical comparisons. Project scope affects defect counts, "
          "and the archive cannot establish flight readiness or guarantee effort or quality.")


if __name__ == "__main__":
    main()
