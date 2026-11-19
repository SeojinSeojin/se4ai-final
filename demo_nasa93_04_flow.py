"""Replay NASA software proposals and monitor the estimates as history grows."""

from bisect import bisect_left
from pathlib import Path
from statistics import median

import ezr


SEED_PROJECTS = 10
MONITOR_PROPOSALS = 12
NEIGHBORS = 5
CHECK_EVERY = 5
TOLERANCE = 0.10
STABLE_CHECKS = 3


def estimate(history, proposal):
    """Estimate each goal from the closest completed projects reporting it."""
    neighbors = sorted(history.rows, key=lambda row: ezr.xdist(history, proposal, row))
    prediction = proposal.copy()
    for goal in history.y:
        values = [row[goal.at] for row in neighbors if row[goal.at] != "?"]
        if values:
            prediction[goal.at] = median(values[:NEIGHBORS])
    return prediction


def decision(history, prediction):
    """Compare the estimated balance of size, effort and defects with history."""
    if any(prediction[goal.at] == "?" for goal in history.y):
        return "QUESTION", "some outcomes could not be estimated"
    scores = sorted(
        ezr.ydist(history, row)
        for row in history.rows
        if all(row[goal.at] != "?" for goal in history.y)
    )
    if not scores:
        return "QUESTION", "no completed project reports all three outcomes"
    rank = bisect_left(scores, ezr.ydist(history, prediction)) / len(scores)
    if rank < 1 / 3:
        return "APPROVE", "estimated trade-off ranks in the best third"
    if rank < 2 / 3:
        return "QUESTION", "estimated trade-off ranks in the middle third"
    return "REJECT", "estimated trade-off ranks in the bottom third"


def monitor(history, proposals):
    return [
        prediction[goal.at]
        for proposal in proposals
        for prediction in [estimate(history, proposal)]
        for goal in history.y
    ]


def largest_change(previous, current):
    """Return the largest relative change, or None for incomplete estimates."""
    if "?" in previous or "?" in current:
        return None
    return max(abs(new - old) / max(abs(old), 1) for old, new in zip(previous, current))


def display(value):
    return "unknown" if value == "?" else f"{value:,.1f}"


def main():
    source = ezr.csv(str(Path(__file__).with_name("data") / "nasa93dem.csv"))
    header = next(source)
    year, project = header.index("YearX"), header.index("idX")
    rows = sorted(source, key=lambda row: (row[year], row[project]))
    history = ezr.Tbl([header, *rows[:SEED_PROJECTS]])
    goal_indexes = [goal.at for goal in history.y]

    def proposal(row):
        visible = ["?"] * len(header)
        for field in history.x:
            visible[field.at] = row[field.at]
        return visible

    monitor_start = len(rows) - MONITOR_PROPOSALS
    probes = [proposal(row) for row in rows[monitor_start:]]
    previous = monitor(history, probes)
    checks = []
    streak = 0
    stable_at = None

    print("NASA software proposal decisions")
    print(f"Replay by year, then project ID, starting with {SEED_PROJECTS} completed projects.")
    print("This replay assumes each project finishes before the next proposal arrives.")
    print(f"Estimates use the middle outcome among up to {NEIGHBORS} similar completed projects.")
    print("Each verdict comes before the replay reveals that project's recorded outcomes.")
    print("The verdict compares estimated software size, staff-months and defects")
    print("with completed projects, favoring more delivered code, less effort and fewer defects.\n")

    for row in rows[SEED_PROJECTS:]:
        prediction = estimate(history, proposal(row))
        verdict, reason = decision(history, prediction)
        size, effort, defects = (display(prediction[at]) for at in goal_indexes)
        print(f"Project {row[project]:2} ({row[year]})  {verdict:8}  "
              f"{effort:>8} staff-months | {defects:>8} defects | "
              f"{size:>6} thousand lines  — {reason}")

        ezr.addRow(history, row)
        count = len(history.rows)
        if count <= monitor_start and (count % CHECK_EVERY == 0 or count == monitor_start):
            current = monitor(history, probes)
            change = largest_change(previous, current)
            checks.append((count, change))
            if change is not None and change <= TOLERANCE:
                streak += 1
                if streak == STABLE_CHECKS:
                    stable_at = count
            else:
                streak = 0
                stable_at = None
            previous = current

    print("\nWhen do the estimates settle?")
    print(f"We tracked the same {MONITOR_PROPOSALS} later proposals without using their outcomes.")
    print(f"Every {CHECK_EVERY} completed projects, and at the end of that check, we measured")
    print("the largest change across all their size, effort and defect estimates.")
    print(f"Enough history means {STABLE_CHECKS} consecutive checks with changes "
          f"of at most {TOLERANCE:.0%}.")
    changes = ", ".join(
        f"{count} projects ({change:.0%})" if change is not None else f"{count} projects (unknown)"
        for count, change in checks
    )
    print(f"Largest changes by history size: {changes}")
    if stable_at is None:
        print(f"By {monitor_start} completed projects, the estimates had yet to settle "
              "by that rule.")
    else:
        print(f"The estimates met that rule at {stable_at} completed projects and "
              f"continued to meet it through {monitor_start}.")


if __name__ == "__main__":
    main()
