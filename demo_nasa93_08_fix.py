"""Find small, historically observed changes for two NASA93 example projects."""

import csv
import math
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
CHANGES = {
    "pmat": "process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tooling",
}
CONTEXT_LABELS = {"cplx": "product complexity"}
RATINGS = dict(zip(
    ("vl", "l", "n", "h", "vh", "xh"),
    ("very low", "low", "nominal", "high", "very high", "extra high"),
))
RANK = {rating: index for index, rating in enumerate(RATINGS)}


def load_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = [name for name in reader.fieldnames if not name.endswith("X")]
        context = [name for name in columns
                   if not name.endswith(("+", "-")) and name not in CHANGES]
        projects = {}
        for row in reader:
            values = {}
            for name in columns:
                raw = row[name].strip()
                values[name] = (None if raw in {"", "?"}
                                else float(raw) if name[0].isupper() else raw)
            projects[row["idX"].strip()] = values
    return projects, context


def rate(project, goal):
    return project[goal] / project[SIZE]


def best_match(projects, context, example_id, goal, limit, context_allowance):
    example = projects[example_id]
    options = []
    for peer_id, peer in projects.items():
        if peer_id == example_id or any(
            row[name] is None
            for row in (example, peer)
            for name in (*context, *CHANGES, SIZE, goal)
        ):
            continue
        if example[SIZE] <= 0 or peer[SIZE] <= 0:
            continue
        ratio = peer[SIZE] / example[SIZE]
        if not 0.5 <= ratio <= 2 or rate(peer, goal) > limit:
            continue
        differences = [name for name in context if example[name] != peer[name]]
        if len(differences) > context_allowance:
            continue
        changes = [name for name in CHANGES if example[name] != peer[name]]
        steps = [RANK[peer[name]] - RANK[example[name]] for name in changes]
        if not steps or min(steps) < 0:
            continue
        score = (len(changes), sum(steps), len(differences), abs(math.log(ratio)), peer_id)
        options.append((score, peer_id, changes, differences))
    return min(options, default=None)


def answer(projects, context, example_id, goal, limit, allowance, unit, benchmark):
    example = projects[example_id]
    size = example[SIZE]
    print(f"Example project {example_id} had {size:g} thousand lines and "
          f"{example[goal]:,.1f} {unit}.")
    print(f"The {benchmark} is {limit:.2f} {unit} per thousand lines, "
          f"or about {limit * size:,.1f} at this size.")
    match = best_match(projects, context, example_id, goal, limit, allowance)
    if match is None:
        print("No comparable historical project supports an upgrade that meets that target.")
        return
    _, peer_id, changes, differences = match
    peer = projects[peer_id]
    print(f"The smallest qualifying bundle changes {len(changes)} ratings.")
    for name in changes:
        print(f"  - Raise {CHANGES[name]} from {RATINGS[example[name]]} to {RATINGS[peer[name]]}.")
    print(f"Historical project {peer_id} recorded {rate(peer, goal):.2f} {unit} per "
          f"thousand lines, equivalent to about {rate(peer, goal) * size:,.1f} "
          f"{unit} at the example's size.")
    for name in differences:
        label = CONTEXT_LABELS.get(name, name)
        print(f"The comparison also had {RATINGS[peer[name]]} {label}, versus "
              f"{RATINGS[example[name]]} in the example. The archive cannot show "
              "whether the proposed changes alone would reach the target.")
    if goal == DEFECTS and all(row[EFFORT] is not None for row in (example, peer)):
        print(f"The comparison's effort rate was {rate(peer, EFFORT):.2f} staff-months "
              f"per thousand lines versus {rate(example, EFFORT):.2f} for the example.")


def main():
    projects, context = load_projects()
    effort_rates, defect_rates = (
        sorted(rate(row, goal) for row in projects.values()
               if row[SIZE] is not None and row[SIZE] > 0 and row[goal] is not None)
        for goal in (EFFORT, DEFECTS)
    )
    print("NASA93 examples for Morgan")
    print("No live proposal, budget, or team record was supplied, so these are historical "
          "examples. Both comparisons keep the example's delivery size as the planning basis.")
    print("The examples were chosen to illustrate available comparisons. Peers are within "
          "a factor of two in size. Other project conditions must match, with one "
          "difference allowed for the budget example.")
    print("Change cost is measured by the number of rating upgrades, then total rating steps. "
          "The archive has no prices for implementing the changes.")

    print("\n1. What is the smallest change that could bring effort in line?")
    answer(projects, context, "39", EFFORT, median(effort_rates), 1,
           "staff-months", "archive median used as a budget proxy")
    print("\n2. What is the cheapest change that could bring defects in line with the best teams?")
    answer(projects, context, "13", DEFECTS, defect_rates[math.ceil(len(defect_rates) / 4) - 1],
           0, "defects", "cutoff for the lowest-defect quarter of the archive")
    print("These are historical comparisons. The size-adjusted figures are planning estimates.")


if __name__ == "__main__":
    main()
