"""Replay NASA93 proposals and check how much the forecasts move."""

from pathlib import Path
from statistics import median

import ezr


WARMUP = 10
NEIGHBORS = 5
PROBE_COUNT = 15
CHECK_EVERY = 5
STABLE_CHECKS = 3
TOLERANCE = 0.10


def proposal_view(history, row):
    proposal = row.copy()
    for col in history.y:
        proposal[col.at] = "?"
    return proposal


def forecast(history, proposal):
    neighbors = sorted(history.rows, key=lambda row: ezr.xdist(history, proposal, row))
    estimate = proposal.copy()
    for col in history.y:
        known = [row[col.at] for row in neighbors if row[col.at] != "?"]
        if known:
            estimate[col.at] = median(known[:NEIGHBORS])
    return estimate


def decision(history, estimate):
    if any(estimate[col.at] == "?" for col in history.y):
        return "QUESTION", "a forecast is missing"
    scores = sorted(
        ezr.ydist(history, row)
        for row in history.rows
        if all(row[col.at] != "?" for col in history.y)
    )
    if len(scores) < WARMUP:
        return "QUESTION", "too few completed projects with all three outcomes"
    score = ezr.ydist(history, estimate)
    lower = scores[len(scores) // 3]
    upper = scores[2 * len(scores) // 3]
    if score < lower:
        return "APPROVE", "compares favorably with completed projects"
    if score > upper:
        return "REJECT", "compares poorly with completed projects"
    return "QUESTION", "falls in the middle of the completed-project range"


def within_tolerance(history, baseline, current):
    return all(
        old[col.at] != "?"
        and new[col.at] != "?"
        and abs(new[col.at] - old[col.at]) <= TOLERANCE * abs(old[col.at])
        for old, new in zip(baseline, current)
        for col in history.y
    )


def main():
    rows = ezr.csv(str(Path(__file__).resolve().parent / "data" / "nasa93dem.csv"))
    history = ezr.Tbl([next(rows)])
    projects = list(rows)
    learning_rows = projects[:-PROBE_COUNT]
    probes = [proposal_view(history, row) for row in projects[-PROBE_COUNT:]]
    id_at = history.names.index("idX")
    goal_labels = {
        "Kloc+": "thousand lines of code",
        "Effort-": "staff-months",
        "Defects-": "defects",
    }

    print("NASA93 proposal review in file order")
    print("Each forecast uses the five closest completed projects by proposal attributes.")
    print("The decision gives equal weight to more delivered code, less effort, and fewer defects.")
    print("The first ten proposals go to manual review while the history builds.")
    print("This replay reveals outcomes after each decision for the first "
          f"{len(learning_rows)} projects and reserves the final {PROBE_COUNT} for the stability check.")
    print()

    baseline = None
    baseline_size = None
    stable_checks = 0
    settled_at = None
    checks = []
    for index, row in enumerate(projects):
        proposal = proposal_view(history, row)
        prior = len(history.rows)
        if prior < WARMUP:
            print(f"Proposal {proposal[id_at]} | QUESTION | only {prior} completed projects")
        else:
            estimate = forecast(history, proposal)
            action, reason = decision(history, estimate)
            values = ", ".join(
                f"{estimate[col.at]:,.1f} {goal_labels[col.txt]}"
                if estimate[col.at] != "?" else f"{goal_labels[col.txt]} unknown"
                for col in history.y
            )
            print(f"Proposal {proposal[id_at]} | {action} | {values} | {reason}")

        if index >= len(learning_rows):
            continue
        ezr.addRow(history, row)
        count = len(history.rows)
        if count < WARMUP or (count % CHECK_EVERY and count != len(learning_rows)):
            continue
        current = [forecast(history, probe) for probe in probes]
        if baseline is None or not within_tolerance(history, baseline, current):
            baseline, baseline_size = current, count
            stable_checks = 0
            settled_at = None
            checks.append(f"{count} (new baseline)")
        else:
            stable_checks += 1
            if stable_checks == STABLE_CHECKS:
                settled_at = count
            checks.append(f"{count} (within tolerance)")

    print("\nHave we seen enough completed projects?")
    print(f"Every {CHECK_EVERY} completed projects, and at the end, check all three "
          f"forecasts for the same {PROBE_COUNT} reserved proposals.")
    print(f"Call the estimates settled after {STABLE_CHECKS} successive checks stay "
          f"within {TOLERANCE:.0%} of the same baseline for every forecast.")
    print("Completed projects at each check | " + ", ".join(checks))
    if settled_at is None:
        print(f"No. After {len(history.rows)} completed projects, the forecasts have "
              f"stayed within tolerance for {stable_checks} of the required "
              f"{STABLE_CHECKS} successive checks since the baseline at {baseline_size}.")
    else:
        print(f"Yes. The forecasts met the stability rule at {settled_at} completed "
              f"projects and stayed within tolerance through {len(history.rows)}.")


if __name__ == "__main__":
    main()
