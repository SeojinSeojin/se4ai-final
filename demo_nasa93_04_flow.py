"""Screen software proposals and track how their estimates change with experience."""

import argparse
from collections import defaultdict
from math import isfinite
from statistics import median

from demo_nasa93_01_remember import load_projects
from demo_nasa93_02_guess import similar_projects


START_SIZE = 25
BATCH_SIZE = 5
TOLERANCE = 0.10
REQUIRED_CHECKS = 3
COMPLEXITIES = ("l", "n", "h", "vh", "xh")


def estimates(peers):
    if peers:
        return median(row[2] for row in peers), median(row[3] for row in peers)


def screen(label, size, complexity, effort_cap, defect_cap, history):
    peers = similar_projects(size, complexity, history)
    forecast = estimates(peers)
    within = sum(row[2] <= effort_cap and row[3] <= defect_cap for row in peers)
    action = "Question"
    if len(peers) >= 3:
        if within / len(peers) >= 0.8:
            action = "Approve"
        elif within / len(peers) <= 0.2:
            action = "Reject"

    summary = (
        f"estimate {forecast[0]:,.1f} staff-months and {forecast[1]:,.0f} defects"
        if forecast else "estimates unavailable"
    )
    reason = (
        f"only {len(peers)} comparable projects"
        if len(peers) < 3 else f"{within} of {len(peers)} comparable projects met both limits"
    )
    print(f"{label} | {action} | {summary} | {reason} "
          f"({effort_cap:,.1f} staff-months, {defect_cap:,.1f} defects).")


def check_stability(panel, records):
    print("\nHow much history does it take for estimates to settle?")
    print(f"Check the same {len(panel)} held-out proposals, covering all five complexity "
          f"ratings, after every batch of up to {BATCH_SIZE} completed projects.")
    print(f"Settled means both estimates are available and move by no more than "
          f"{TOLERANCE:.0%} for every proposal, for at least {REQUIRED_CHECKS} "
          "consecutive checks through the end of the replay.")

    previous = None
    stable_since = None
    streak = 0
    for size in [*range(START_SIZE, len(records), BATCH_SIZE), len(records)]:
        current = [
            estimates(similar_projects(kloc, complexity, records[:size]))
            for _, kloc, _, _, complexity in panel
        ]
        if previous is not None:
            steady = sum(
                old is not None and new is not None
                and all(abs(a - b) <= TOLERANCE * abs(a) for a, b in zip(old, new))
                for old, new in zip(previous, current)
            )
            print(f"  {size:>2} past projects | {steady} of {len(panel)} proposals had steady estimates")
            if steady == len(panel):
                if streak == 0:
                    stable_since = size
                streak += 1
            else:
                streak = 0
        previous = current

    if streak >= REQUIRED_CHECKS:
        print(f"The final steady run began at {stable_since} past projects "
              f"and lasted {streak} checks.")
    else:
        print(f"The estimates had yet to settle by {len(records)} past projects "
              "under this rule.")


def replay(projects):
    # Keep every ninth proposal within each complexity rating outside the history.
    by_complexity = defaultdict(list)
    for project in projects:
        by_complexity[project[4]].append(project)
    panel = [row for group in by_complexity.values() for row in group[::9]]
    held_out = {row[0] for row in panel}
    records = [row for row in projects if row[0] not in held_out]

    history = records[:START_SIZE]
    effort_rate = median(effort / size for _, size, effort, _, _ in history)
    defect_rate = median(defects / size for _, size, _, defects, _ in history)
    print(f"Replay in CSV order, starting with {START_SIZE} completed projects.")
    print("Screen each arrival before adding its completed results to the history.")
    print("The demo uses example limits per 1,000 planned lines based on the starter "
          f"projects' median rates ({effort_rate:.2f} staff-months and "
          f"{defect_rate:.2f} defects).")
    for project in records[START_SIZE:]:
        project_id, size, _, _, complexity = project
        screen(f"Proposal {project_id:>2}", size, complexity,
               size * effort_rate, size * defect_rate, history)
        history.append(project)
    check_stability(panel, records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal", nargs=4,
                        metavar=("KLOC", "COMPLEXITY", "STAFF_MONTHS", "DEFECTS"),
                        help="screen one new proposal using its planned size, complexity "
                             "(l, n, h, vh, xh), and effort and defect limits")
    args = parser.parse_args()
    projects = [
        row for row in load_projects()
        if None not in row[1:4] and row[1] > 0 and row[4] in COMPLEXITIES
    ]
    if args.proposal:
        kloc, complexity, effort, defects = args.proposal
        try:
            size, effort_cap, defect_cap = map(float, (kloc, effort, defects))
        except ValueError:
            parser.error("size and limits must be numbers")
        if (complexity not in COMPLEXITIES or not all(map(isfinite, (size, effort_cap, defect_cap)))
                or size <= 0 or min(effort_cap, defect_cap) < 0):
            parser.error("supply positive size, a known complexity, and nonnegative finite limits")

    print("Approve if at least 80% of comparable projects met both limits. Reject if "
          "at most 20% did. Question the rest or when fewer than three peers are available.")
    print("Peers are up to five projects with the same complexity and the closest "
          "proportional size. Estimates are their median outcomes.")
    if args.proposal:
        screen("New proposal", size, complexity, effort_cap, defect_cap, projects)
    else:
        replay(projects)


if __name__ == "__main__":
    main()
