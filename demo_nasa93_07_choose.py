"""Screen historical team and process setups with a small outcome review."""

import csv
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import median

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SETUP_FIELDS = ("team", "resl", "pmat")
LABELS = {"l": "low", "n": "nominal", "h": "high", "vh": "very high"}
FILES_PER_SETUP = 3
FLIGHT_SIZE = (20, 75)  # Thousands of lines
FLIGHT_BUDGET = 500  # Staff-months


def value(row, column):
    raw = row[column].strip()
    if raw == "?":
        return None
    return float(raw) if column[0].isupper() else raw


def describe(setup):
    team, risk, maturity = (LABELS.get(rating, rating) for rating in setup)
    return f"{team} team cohesion, {risk} risk resolution, {maturity} process maturity"


def summarize(groups, goals, reviewed):
    summaries = {}
    for setup, rows in groups.items():
        complete = []
        for row in rows:
            project_id = row["idX"].strip()
            if project_id not in reviewed:
                reviewed[project_id] = {goal: value(row, goal) for goal in goals}
            outcomes = reviewed[project_id]
            if all(result is not None for result in outcomes.values()):
                complete.append(outcomes)
        if complete:
            medians = {goal: median(row[goal] for row in complete) for goal in goals}
            peak_effort = max(row["Effort-"] for row in complete)
            summaries[setup] = medians, len(complete), peak_effort
    return summaries


def balanced_winner(summaries, goals):
    ranges = {}
    for goal in goals:
        results = [medians[goal] for medians, _, _ in summaries.values()]
        ranges[goal] = min(results), max(results)

    def score(setup):
        medians, _, _ = summaries[setup]
        total = 0.0
        for goal, (low, high) in ranges.items():
            if high > low:
                gain = medians[goal] - low if goal.endswith("+") else high - medians[goal]
                total += gain / (high - low)
        return total

    return max(summaries, key=score)


def report_setup(setup, medians, count):
    print(f"  {describe(setup)}")
    basis = "One project with complete results" if count == 1 else f"Median across {count} projects"
    print(f"    {basis} — "
          f"{medians['Kloc+']:g} thousand lines, {medians['Effort-']:,.1f} staff-months, "
          f"{medians['Defects-']:,.0f} defects.")


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        goals = [column for column in reader.fieldnames if column.endswith(("+", "-"))]
        catalog = list(reader)

    general = defaultdict(list)
    flight = defaultdict(list)
    for row in catalog:
        # Use catalog ratings and scope to choose files before consulting outcomes.
        setup = tuple(value(row, column) for column in SETUP_FIELDS)
        if None in setup:
            continue
        general[setup].append(row)
        size = value(row, "Kloc+")
        if (value(row, "rely") == "vh" and size is not None
                and FLIGHT_SIZE[0] <= size <= FLIGHT_SIZE[1]):
            flight[setup].append(row)

    rng = Random(42)
    sample = {setup: rng.sample(rows, min(FILES_PER_SETUP, len(rows)))
              for setup, rows in sorted(general.items())}
    reviewed = {}
    results = summarize(sample, goals, reviewed)

    print("1. Best overall setup for an initial budget review")
    print(f"Checked outcomes for {len(reviewed)} of {len(catalog)} past projects, "
          f"using a random sample of up to {FILES_PER_SETUP} per setup.")
    if results:
        winner = balanced_winner(results, goals)
        print(f"Start with {describe(winner)}.")
        print("The ranking gives equal weight to more delivered code, fewer staff-months, "
              "and fewer defects, scaling each measure across the sampled setup medians.")
        for setup, (medians, count, _) in results.items():
            report_setup(setup, medians, count)
        print("The archive has only one team cohesion rating and one risk resolution rating. "
              "The small samples compare process maturity across projects with different scopes "
              "and requirements.")
    else:
        print("The sampled files contain no complete outcomes to rank.")

    print("\n2. Fewest defects within the budget for a high-reliability flight project")
    print(f"Assume a cap of {FLIGHT_BUDGET} staff-months and a scope of "
          f"{FLIGHT_SIZE[0]}–{FLIGHT_SIZE[1]} thousand lines. Use historical projects "
          "with very high required reliability as flight analogs.")
    analogs = summarize(flight, goals, reviewed)
    eligible = []
    for setup, rows in flight.items():
        if setup not in analogs:
            print(f"  {describe(setup)} — no complete outcomes.")
            continue
        medians, count, peak = analogs[setup]
        report_setup(setup, medians, count)
        print(f"    Highest recorded effort among complete files was {peak:,.1f} staff-months.")
        if count < len(rows):
            print(f"    {len(rows) - count} matching files had missing outcomes.")
        if count == len(rows) and peak <= FLIGHT_BUDGET:
            eligible.append(setup)

    if eligible:
        winner = min(eligible, key=lambda setup: (
            analogs[setup][0]["Defects-"], analogs[setup][0]["Effort-"]))
        print(f"Shortlist {describe(winner)}. It gives the lowest median defect count "
              "among setups whose matching projects all stayed within budget.")
        if analogs[winner][1] == 1:
            print("The shortlist rests on one project. That is too little evidence "
                  "for flight budget sign-off.")
    else:
        print("No setup had complete matching evidence of staying within budget on "
              "every reviewed project.")

    print(f"Both answers used {len(reviewed)} distinct project outcome lookups "
          f"out of {len(catalog)} records.")
    print("Reviewed project IDs — " + ", ".join(sorted(reviewed, key=int)))


if __name__ == "__main__":
    main()
