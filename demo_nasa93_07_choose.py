"""Choose historical NASA software setups with a limited outcome review."""

import csv
import math
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
REVIEW_LIMIT = 12
FLIGHT_SIZE_BAND = (50, 100)  # Illustrative scope in thousands of lines.
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"

SETUP = {
    "team": "team cohesion",
    "pmat": "process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
    "sced": "schedule rating",
}
RATINGS = dict(vl="very low", l="low", n="nominal", h="high", vh="very high",
               xh="extra high")


def read_archive():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        goals = [name for name in reader.fieldnames if name.endswith(("+", "-"))]
        inputs = [name for name in reader.fieldnames
                  if not name.endswith(("+", "-", "X"))]
        rows = [{name: value.strip() for name, value in row.items()} for row in reader]
    return rows, inputs, goals


def choose_files(rows, inputs):
    """Cover different setups before opening any outcome fields."""
    profiles = [tuple(row[name] for name in inputs) for row in rows]
    counts = {}
    for profile in profiles:
        counts[profile] = counts.get(profile, 0) + 1

    def distance(left, right):
        return sum(a == "?" or b == "?" or a != b
                   for a, b in zip(left, right))

    remaining = list(range(len(rows)))
    selected = []
    while remaining and len(selected) < REVIEW_LIMIT:
        def priority(index):
            profile = profiles[index]
            nearest = min((distance(profile, profiles[other]) for other in selected),
                          default=0)
            return nearest, counts[profile]

        chosen = max(remaining, key=priority)
        selected.append(chosen)
        remaining.remove(chosen)
    return selected


def review(row, goals):
    if any(row[name] == "?" for name in goals):
        return None
    return {name: float(row[name]) for name in goals}


def balanced_choice(outcomes, goals):
    # Log scaling keeps the largest historical projects from setting the
    # scale by themselves. Give each outcome the same weight.
    logged = {index: {name: math.log1p(result[name]) for name in goals}
              for index, result in outcomes.items()}
    bounds = {name: (min(result[name] for result in logged.values()),
                     max(result[name] for result in logged.values()))
              for name in goals}

    def loss(index):
        gaps = []
        for name in goals:
            low, high = bounds[name]
            if high == low:
                continue
            value = logged[index][name]
            ideal = high if name.endswith("+") else low
            gaps.append(((value - ideal) / (high - low)) ** 2)
        return sum(gaps)

    return min(outcomes, key=loss)


def describe(row, outcome):
    print(f"  Historical project {row['idX']} delivered {outcome[SIZE]:g} thousand "
          f"lines in {outcome[EFFORT]:g} staff-months with {outcome[DEFECTS]:,.0f} "
          "defects in the archive.")
    for name, label in SETUP.items():
        rating = RATINGS.get(row[name], row[name]) if row[name] != "?" else "unknown"
        print(f"    {label.capitalize()}: {rating}")


def main():
    rows, inputs, goals = read_archive()
    opened = {}

    def open_file(index):
        if index not in opened:
            opened[index] = review(rows[index], goals)
        return opened[index]

    sample = choose_files(rows, inputs)
    balanced = {index: open_file(index) for index in sample if open_file(index) is not None}
    print("1. Best all-around setup from a limited review")
    print(f"  Reviewed {len(sample)} of {len(rows)} project records for this choice "
          f"({len(balanced)} with all three outcomes). The sample covers different "
          "setups using their recorded ratings.")
    print("  The ranking gives equal weight to delivering more software, using fewer "
          "staff-months, and recording fewer defects, on a relative scale.")
    if balanced:
        choice = balanced_choice(balanced, goals)
        describe(rows[choice], balanced[choice])
    else:
        print("  The reviewed files have no complete outcomes to rank.")

    print("\n2. Fewest defects within a provisional flight budget")
    low, high = FLIGHT_SIZE_BAND
    print(f"  Assumed a project of {low}–{high} thousand lines. The archive has no "
          "flight label, so very high or extra high required reliability is the proxy.")
    peers = {}
    for index, row in enumerate(rows):
        # Use size as a catalog field here so we only review effort and
        # defect outcomes for records in the comparison band.
        if row["rely"] in {"vh", "xh"} and row[SIZE] != "?":
            if low <= float(row[SIZE]) <= high:
                outcome = open_file(index)
                if outcome is not None:
                    peers[index] = outcome

    if peers:
        budget = median(result[EFFORT] for result in peers.values())
        eligible = [index for index, result in peers.items() if result[EFFORT] <= budget]
        choice = min(eligible, key=lambda i: (peers[i][DEFECTS], peers[i][EFFORT]))
        print(f"  With no budget supplied, used the median effort of the {len(peers)} "
              f"comparable projects as a ceiling of {budget:g} staff-months. "
              f"{len(eligible)} projects met it.")
        describe(rows[choice], peers[choice])
    else:
        print("  No comparable record has complete outcomes, so the archive supports "
              "no recommendation under these assumptions.")

    print(f"\nTotal project records whose effort and defect fields were reviewed: "
          f"{len(opened)} of {len(rows)}.")
    if len({row["team"] for row in rows}) == 1:
        print("Team cohesion has the same rating across the archive, so these data "
              "cannot show whether changing it would improve results.")
    print("Use the recommended setups as historical benchmarks. Actual staffing and "
          "defect counts depend on the new project's scope and constraints.")


if __name__ == "__main__":
    main()
