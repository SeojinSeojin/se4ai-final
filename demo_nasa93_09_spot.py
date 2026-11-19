"""Screen NASA93 effort records and compare them with similar projects."""

import csv
import math
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
EFFORT = "Effort-"
PEER_COUNT = 7
MIN_PEERS = 3
EFFORT_FACTOR = 2


def read_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        projects = []
        for row in reader:
            project = {}
            for name, raw in row.items():
                value = raw.strip()
                if value in {"", "?"}:
                    project[name] = None
                elif name[0].isupper() and not name.endswith("X"):
                    number = float(value)
                    project[name] = number if math.isfinite(number) else None
                else:
                    project[name] = value
            projects.append(project)
    return projects


def peer_distance(project, candidate, drivers):
    size_gap = abs(math.log2(project[SIZE] / candidate[SIZE]))
    # Missing ratings contribute a neutral penalty instead of a free match.
    differences = [
        0.5 if project[key] is None or candidate[key] is None
        else float(project[key] != candidate[key])
        for key in drivers
    ]
    rating_gap = sum(differences) / len(differences) if differences else 0
    return size_gap / 2 + rating_gap


def compare_effort(project, projects, drivers):
    peers = [
        candidate for candidate in projects
        if candidate is not project and 0.25 <= candidate[SIZE] / project[SIZE] <= 4
    ]
    peers.sort(key=lambda candidate: peer_distance(project, candidate, drivers))
    peers = peers[:PEER_COUNT]
    if len(peers) < MIN_PEERS:
        return None

    # Compare staff-months per KLOC, then express the benchmark at the project's size.
    expected = project[SIZE] * median(peer[EFFORT] / peer[SIZE] for peer in peers)
    return project[EFFORT] / expected, expected, peers


def describe(project):
    return (f"Project {project['idX']}: {project[SIZE]:,.2f} KLOC, "
            f"{project[EFFORT]:,.1f} staff-months")


def main():
    projects = read_projects()
    valid = [
        project for project in projects
        if all(project[key] is not None and project[key] > 0 for key in (SIZE, EFFORT))
    ]
    drivers = [
        key for key in projects[0]
        if not key[0].isupper() and not key.endswith(("+", "-", "X"))
        and len({project[key] for project in valid if project[key] is not None}) > 1
    ] if projects else []
    print(f"NASA93 effort review | {len(projects)} projects | KLOC = thousand lines of code")

    print("\n1. Records to check against the original estimates and time logs")
    for project in projects:
        if project not in valid:
            print(f"  Project {project['idX']}: missing or nonpositive size or effort; "
                  "excluded from comparisons.")

    if not valid:
        print("  No usable size and effort records.")
        print("\n2. Effort versus similar projects\n  No peer comparisons available.")
        return

    log_rates = [math.log(project[EFFORT] / project[SIZE]) for project in valid]
    center = median(log_rates)
    spread = 1.4826 * median(abs(rate - center) for rate in log_rates)
    comparisons = []
    for project, rate in zip(valid, log_rates):
        comparison = compare_effort(project, valid, drivers)
        if comparison is not None:
            comparisons.append((project, comparison))
        if abs(rate - center) > 3.5 * spread:
            peer_context = (
                f"{comparison[0]:.2f}x the peer benchmark" if comparison
                else "too few peers for comparison"
            )
            print(f"  {describe(project)}; {math.exp(rate):.1f} staff-months/KLOC "
                  f"({math.exp(rate - center):.2f}x the dataset median; {peer_context}).")
    print(f"  Dataset median: {math.exp(center):.1f} staff-months/KLOC. "
          "The screen uses 3.5 robust standard deviations on the log effort rate.")
    print("  Check the recorded size and effort units. Unusual rates can reflect real project costs.")

    print("\n2. Effort versus similar projects")
    print("  Each benchmark uses up to seven other projects closest in size and recorded "
          "project ratings, then scales their median effort per KLOC to the project's size.")
    print("  Projects must be within a factor of four in size to qualify as peers.")
    print(f"  Compared {len(comparisons)} of {len(valid)} usable projects "
          f"(at least {MIN_PEERS} peers required).")

    comparisons.sort(key=lambda entry: entry[1][0])
    for heading, group in (
        ("At least twice the peer effort", [
            entry for entry in reversed(comparisons) if entry[1][0] >= EFFORT_FACTOR
        ]),
        ("At most half the peer effort", [
            entry for entry in comparisons if entry[1][0] <= 1 / EFFORT_FACTOR
        ]),
    ):
        print(f"\n  {heading} ({len(group)})")
        for project, (ratio, expected, peers) in group:
            peer_ids = ", ".join(peer["idX"] for peer in peers)
            print(f"  {describe(project)} vs {expected:,.1f} expected "
                  f"({ratio:.2f}x; peers {peer_ids})")


if __name__ == "__main__":
    main()
