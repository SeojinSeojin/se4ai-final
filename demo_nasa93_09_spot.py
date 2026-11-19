"""Spot records to verify and unusually high or low effort among size peers."""

from math import exp, isfinite, log
from statistics import median, quantiles

from demo_marketing_02_guess import similar_customers
from demo_nasa93_01_remember import DEFECTS, EFFORT, SIZE, read_projects

LABELS = {SIZE: "Size in thousands of lines", EFFORT: "Staff-months", DEFECTS: "Defects"}
PEERS, MIN_PEERS, SHOW = 7, 3, 5
SIZE_FACTOR, EFFORT_FACTOR = 2, 2
LOG_SIZE = "log_size"


def valid(value, minimum):
    return value is not None and isfinite(value) and value > minimum


def unusual_effort_range(projects):
    rates = [
        log(p[EFFORT]) - log(p[SIZE]) for p in projects
        if valid(p[SIZE], 0) and valid(p[EFFORT], 0)
    ]
    if len(rates) < 4:
        return 0, float("inf")
    lower, _, upper = quantiles(rates, method="inclusive")
    spread = upper - lower
    return exp(lower - 3 * spread), exp(upper + 3 * spread)


def review_flags(project, lower, upper):
    for field, label in LABELS.items():
        value = project[field]
        if value is not None and (
            not isfinite(value) or value < 0 or (field != DEFECTS and value == 0)
        ):
            yield f"{label} recorded as {value:,g}"
    size, effort = project[SIZE], project[EFFORT]
    if valid(size, 0) and valid(effort, 0) and not lower <= effort / size <= upper:
        yield (f"{effort:,g} staff-months for {size:,g} thousand lines "
               f"({effort / size:,.1f} staff-months per thousand lines)")


def effort_gaps(history):
    closest = similar_customers(history, (LOG_SIZE,), (EFFORT,))
    for project_id, project in history:
        size, actual = project[SIZE], project[EFFORT]
        peers = [
            peer[EFFORT] for peer_id, peer in closest(project)
            if peer_id != project_id and size / SIZE_FACTOR <= peer[SIZE] <= size * SIZE_FACTOR
        ][:PEERS]
        if len(peers) >= MIN_PEERS:
            typical = median(peers)
            yield actual / typical, project_id, size, actual, typical, len(peers)


def main():
    projects = list(read_projects())
    lower, upper = unusual_effort_range(projects)
    print("Which project records should we verify for possible typos?")
    print("Check invalid counts and extreme effort for the amount of code delivered.")
    print(f"The historical screen flags rates outside {lower:,.2f} to {upper:,.2f} "
          "staff-months per thousand lines. It uses a wide band around the middle "
          "half of historical rates on a logarithmic scale.")
    history = []
    flagged = 0
    for project in projects:
        project_id = project["idX"]
        flags = list(review_flags(project, lower, upper))
        if flags:
            flagged += 1
            print(f"  Project {project_id} — " + "; ".join(flags) + ".")
        elif valid(project[SIZE], 0) and valid(project[EFFORT], 0):
            history.append((project_id, {**project, LOG_SIZE: log(project[SIZE])}))
    print(f"{flagged} of {len(projects)} records flagged. Check the original records "
          "to establish whether the figures are correct.")

    print("\nWhich projects used far more or far less effort than similar projects?")
    print(f"We use the median effort of the {MIN_PEERS} to {PEERS} other projects closest in "
          f"relative size, between half and twice the project's size. Records flagged above "
          "are left out. Other cost drivers can also explain the gaps.")
    gaps = sorted(effort_gaps(history))
    print(f"Compared {len(gaps)} of {len(projects)} projects. Showing up to {SHOW} per "
          "direction, ranked by the ratio of recorded to typical effort.")
    for title, examples in (
        ("At least twice the typical effort", [g for g in reversed(gaps) if g[0] >= EFFORT_FACTOR]),
        ("At most half the typical effort", [g for g in gaps if g[0] <= 1 / EFFORT_FACTOR]),
    ):
        print(f"\n{title}")
        if not examples:
            print("  No projects met this threshold.")
        for ratio, project_id, size, actual, typical, count in examples[:SHOW]:
            print(f"  Project {project_id} — {size:,g} thousand lines, "
                  f"{actual:,g} staff-months vs. {typical:,g} typical for {count} peers "
                  f"({ratio:.2f} times typical, {actual - typical:+,g} staff-months).")


if __name__ == "__main__":
    main()
