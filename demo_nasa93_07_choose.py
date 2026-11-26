"""Use a small historical outcome audit to compare NASA software setups."""

import argparse
import csv
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import median


DATA = Path(__file__).with_name("data") / "nasa93dem.csv"
SETUP = {
    "team": "team cohesion",
    "pmat": "process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "tool": "tool support",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def read_archive():
    with DATA.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        goals = [name for name in reader.fieldnames if name.endswith(("+", "-"))]
        # Keep outcome cells sealed until a project's row is selected for review.
        metadata, outcomes = [], []
        for row in reader:
            outcomes.append({name: row.pop(name).strip() for name in goals})
            metadata.append({
                name: value.strip()
                for name, value in row.items() if not name.endswith("X")
            })
    return goals, metadata, outcomes


def setup_of(row):
    setup = tuple(row[name] for name in SETUP)
    return setup if "?" not in setup else None


def describe(setup):
    return ", ".join(
        f"{RATINGS.get(rating, rating)} {label}"
        for label, rating in zip(SETUP.values(), setup)
    )


def rank_setups(groups, goals, review):
    """Rank by equal-weight distance from the best audited goal values."""
    samples = {}
    for setup, indices in groups.items():
        rows = [review(index) for index in indices]
        complete = [row for row in rows if all(row[g] is not None for g in goals)]
        if complete:
            samples[setup] = complete
    if not samples:
        return []

    bounds = {}
    for goal in goals:
        values = [math.log1p(row[goal]) for rows in samples.values() for row in rows]
        bounds[goal] = min(values), max(values)

    def distance(row):
        gaps = []
        for goal, (low, high) in bounds.items():
            if high > low:
                value = math.log1p(row[goal])
                gap = high - value if goal.endswith("+") else value - low
                gaps.append(gap / (high - low))
        return math.sqrt(sum(gap ** 2 for gap in gaps) / len(gaps)) if gaps else 0

    return sorted(
        samples,
        key=lambda setup: (
            median(distance(row) for row in samples[setup]), -len(samples[setup]), setup
        ),
    )


def general_choice(groups, goals, review):
    rng = random.Random(93)
    candidates = {
        setup: rng.sample(indices, k=5)
        for setup, indices in sorted(
            groups.items(), key=lambda item: (-len(item[1]), item[0])
        )[:6]
        if len(indices) >= 5
    }
    first_round = {setup: indices[:2] for setup, indices in candidates.items()}
    finalists = rank_setups(first_round, goals, review)[:3]
    # Keep the first-round results as scoring references in the final round.
    audited = dict(first_round)
    audited.update({setup: candidates[setup] for setup in finalists})
    ranking = rank_setups(audited, goals, review)
    winner = next((setup for setup in ranking if setup in finalists), None)

    print("1. Best overall setup from a small file review")
    print(f"   Screened {len(groups)} setups by archive frequency, reviewed two projects"
          f" each for {len(candidates)} common setups, then reviewed three more"
          f" each for {len(finalists)} finalists.")
    print("   The score gives equal weight on a log scale to delivering more code,"
          " using fewer staff-months and recording fewer defects.")
    if winner is None:
        print("   No setup had enough recorded outcomes to recommend.")
        return
    rows = [review(index) for index in audited[winner]]
    rows = [row for row in rows if all(row[goal] is not None for goal in goals)]
    print(f"   Choose {describe(winner)}.")
    print(f"   Median outcomes across {len(rows)} reviewed projects with this setup"
          f" were {median(row['Kloc+'] for row in rows):,.1f} thousand lines of code,"
          f" {median(row['Effort-'] for row in rows):,.1f} staff-months and"
          f" {median(row['Defects-'] for row in rows):,.0f} defects.")
    print("   This is the best-supported pick among the finalists. The archive"
          " cannot isolate the effects of individual ratings.")


def flight_choice(groups, metadata, review, budget, size):
    print("\n2. Fewest defects for a failure-critical flight project")
    print(f"   Planning assumptions are {size:g} thousand lines of code and a cap"
          f" of {budget:,.0f} staff-months.")
    print("   Used very high required reliability as the flight proxy because the"
          " archive has no flight/ground label. Compared projects within 50%"
          " of the planned size.")

    comparable = defaultdict(list)
    reviewed = 0
    for setup, indices in groups.items():
        for index in indices:
            if metadata[index]["rely"] != "vh":
                continue
            reviewed += 1
            row = review(index)
            if (
                all(row[goal] is not None for goal in ("Kloc+", "Effort-", "Defects-"))
                and size / 2 <= row["Kloc+"] <= size * 1.5
            ):
                comparable[setup].append(row)

    eligible = []
    for setup, rows in comparable.items():
        if len(rows) < 2:
            continue
        effort = median(row["Effort-"] for row in rows)
        defects = median(row["Defects-"] for row in rows)
        if all(row["Effort-"] <= budget for row in rows):
            eligible.append((defects, effort, setup))

    print(f"   Reviewed {reviewed} very-high-reliability projects. "
          f"{sum(map(len, comparable.values()))} were comparable in size.")
    if not eligible:
        print("   No setup had at least two comparable projects that all stayed"
              " within the cap. The archive provides no budget-qualified pick.")
        return

    defects, effort, winner = min(eligible)
    rows = comparable[winner]
    low, high = min(row["Effort-"] for row in rows), max(row["Effort-"] for row in rows)
    print(f"   Choose {describe(winner)}.")
    print(f"   Median for {len(rows)} comparable projects was {defects:,.0f} defects"
          f" at {effort:,.1f} staff-months. Effort ranged from {low:,.1f} to"
          f" {high:,.1f} staff-months.")
    if len(eligible) == 1:
        print("   This was the only setup with at least two comparable projects"
              " that all stayed within the cap.")
    else:
        print(f"   This had the lowest median defect count among {len(eligible)}"
              " setups that met the evidence and budget criteria.")
    print("   Historical results cannot guarantee a budget or defect count.")


def positive_number(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("enter a finite number greater than zero")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=positive_number, default=2000,
                        help="flight effort cap in staff-months (default: 2000)")
    parser.add_argument("--size", type=positive_number, default=50,
                        help="planned flight size in thousands of lines (default: 50)")
    args = parser.parse_args()

    goals, metadata, outcomes = read_archive()
    groups = defaultdict(list)
    for index, row in enumerate(metadata):
        setup = setup_of(row)
        if setup is not None:
            groups[setup].append(index)

    reviewed = {}

    def review(index):
        if index not in reviewed:
            reviewed[index] = {
                goal: None if value == "?" else float(value)
                for goal, value in outcomes[index].items()
            }
        return reviewed[index]

    general_choice(groups, goals, review)
    print(f"   Opened outcomes for {len(reviewed)} of {len(metadata)} archived projects.")
    flight_choice(groups, metadata, review, args.budget, args.size)
    print(f"\nTogether the two answers used {len(reviewed)} distinct project outcomes"
          f" out of {len(metadata)} archived projects.")


if __name__ == "__main__":
    main()
