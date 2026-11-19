"""Find small, historically observed changes for two NASA93 example projects."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


LEVELS = ("vl", "l", "n", "h", "vh", "xh")
LEVEL_NAMES = ("very low", "low", "nominal", "high", "very high", "extra high")
EFFORT = "Effort-"
DEFECTS = "Defects-"
SIZE = "Kloc+"
EFFORT_ACTIONS = {"cplx": "product complexity"}
QUALITY_ACTIONS = {
    "pmat": "process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
}


def load_projects():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        drivers = [
            name for name in reader.fieldnames
            if not name.endswith(("X", "+", "-"))
        ]
        projects = []
        for row in reader:
            project = {}
            for name, raw in row.items():
                value = raw.strip()
                if value == "?":
                    project[name] = None
                elif name[0].isupper() and not name.endswith("X"):
                    project[name] = float(value)
                else:
                    project[name] = value
            projects.append(project)
    return projects, drivers


def comparable_projects(projects, case, outcome):
    """Use projects between half and twice the example's size."""
    return [
        peer for peer in projects
        if peer is not case and peer[SIZE] is not None
        and case[SIZE] / 2 <= peer[SIZE] <= case[SIZE] * 2
        and peer[outcome] is not None
    ]


def find_change(case, peers, drivers, outcome, target, actions):
    """Rank observed profiles by total rating steps, then by fields changed."""
    profiles = defaultdict(list)
    for peer in peers:
        changes = []
        for name in drivers:
            before, after = case[name], peer[name]
            if before is None or after is None:
                break
            if before == after:
                continue
            if name not in actions or before not in LEVELS or after not in LEVELS:
                break
            steps = LEVELS.index(after) - LEVELS.index(before)
            if (outcome == EFFORT and steps > 0) or (outcome == DEFECTS and steps < 0):
                break
            changes.append((name, before, after, abs(steps)))
        else:
            profiles[tuple(changes)].append(peer)

    options = []
    for changes, matches in profiles.items():
        estimate = median(peer[outcome] / peer[SIZE] for peer in matches) * case[SIZE]
        if estimate <= target:
            options.append((changes, estimate, matches))

    return min(
        options,
        key=lambda option: (
            sum(change[3] for change in option[0]),
            len(option[0]),
            -len(option[2]),
            option[1],
        ),
        default=None,
    )


def report(case, peers, drivers, outcome, target, actions, unit):
    print(f"Project {case['idX']} is the historical stand-in "
          f"({case[SIZE]:g} thousand lines of code).")
    print(f"Recorded: {case[outcome]:,.1f} {unit}. Target: at most {target:,.1f} {unit}.")
    result = find_change(case, peers, drivers, outcome, target, actions)
    if result is None:
        print("No comparable project supports an eligible change that reaches this target.")
        return

    changes, estimate, matches = result
    if changes:
        for name, before, after, _ in changes:
            start = LEVEL_NAMES[LEVELS.index(before)]
            finish = LEVEL_NAMES[LEVELS.index(after)]
            print(f"  Change {actions[name]} from {start} to {finish}.")
        steps = sum(change[3] for change in changes)
        print(f"Total change: {steps} rating {'step' if steps == 1 else 'steps'}.")
    else:
        print("The comparable projects support meeting the target with the current ratings.")
    ids = ", ".join(peer["idX"] for peer in matches)
    print(f"At the same code size, the historical comparison suggests "
          f"about {estimate:,.1f} {unit} (comparison projects {ids}).")


def main():
    projects, drivers = load_projects()
    by_id = {project["idX"]: project for project in projects}

    print("1. What is the smallest change that would bring the proposal within budget?")
    proposal = by_id["88"]
    effort_peers = comparable_projects(projects, proposal, EFFORT)
    print("For this example, assume a budget of 1,500 staff-months and fixed code size.")
    report(proposal, effort_peers, drivers, EFFORT, 1500, EFFORT_ACTIONS, "staff-months")

    print("\n2. What is the cheapest change that would bring defects in line with our best teams?")
    team = by_id["13"]
    quality_peers = comparable_projects(projects, team, DEFECTS)
    rates = sorted(peer[DEFECTS] / peer[SIZE] for peer in quality_peers)
    cutoff = rates[(len(rates) - 1) // 4]
    print(f"Use the lowest-defect quarter of similarly sized projects as the benchmark "
          f"({cutoff:.2f} defects per thousand lines at the cutoff).")
    report(team, quality_peers, drivers, DEFECTS, cutoff * team[SIZE],
           QUALITY_ACTIONS, "defects")

    print("\nBoth searches keep code size fixed when estimating outcomes and compare "
          "projects whose other recorded ratings match. Each rating step counts equally "
          "because the data has no implementation prices. Historical comparisons "
          "suggest options to investigate and cannot establish what the changes will achieve.")


if __name__ == "__main__":
    main()
