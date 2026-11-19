"""Replay NASA93 proposals and monitor how estimates move as evidence grows."""

from pathlib import Path
from statistics import median

import ezr


WARMUP = 12
NEIGHBORS = 5
CHECK_EVERY = 5
TOLERANCE = 0.10
STABLE_CHECKS = 3


def estimate(history, proposal):
    """Use completed projects with the closest known proposal characteristics."""
    if not any(proposal[col.at] != "?" for col in history.x):
        return None
    ranked = sorted(history.rows, key=lambda row: ezr.xdist(history, proposal, row))
    predictions = proposal.copy()
    for col in history.y:
        observed = [row[col.at] for row in ranked if row[col.at] != "?"]
        if not observed:
            return None
        predictions[col.at] = median(observed[:NEIGHBORS])
    return predictions


def advice(history, prediction):
    if prediction is None:
        return "QUESTION", "too little information for an estimate"
    scores = sorted(
        ezr.ydist(history, row) for row in history.rows
        if all(row[col.at] != "?" for col in history.y)
    )
    if len(scores) < 3:
        return "QUESTION", "too few completed projects with all outcomes"
    score = ezr.ydist(history, prediction)
    if score <= scores[len(scores) // 3]:
        return "APPROVE", "estimated trade-off places it in the best historical third"
    if score > scores[2 * len(scores) // 3]:
        return "REJECT", "estimated trade-off places it in the weakest historical third"
    return "QUESTION", "estimated trade-off falls between the review cutoffs"


def audit_snapshot(history, audit):
    return [estimate(history, proposal) for proposal in audit]


def largest_change(previous, current, goals):
    if any(row is None for row in previous + current):
        return float("inf")
    return max(
        abs(new[col.at] - old[col.at]) / max(abs(old[col.at]), 1)
        for old, new in zip(previous, current)
        for col in goals
    )


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    names, *projects = ezr.csv(str(path))
    history = ezr.Tbl([names, *projects[:WARMUP]])
    incoming = projects[WARMUP:]
    audit_indices = set(range(4, len(incoming), 5))

    def proposal(row):
        masked = row.copy()
        for col in history.y:
            masked[col.at] = "?"
        return masked

    audit = [proposal(row) for index, row in enumerate(incoming) if index in audit_indices]
    previous = audit_snapshot(history, audit)
    checks = []
    stable_streak = 0
    stable_at = None
    labels = {"Kloc+": "thousand lines", "Effort-": "staff-months", "Defects-": "defects"}

    print("NASA93 proposal decisions")
    print(f"Replay in file order, starting with {WARMUP} completed projects.")
    print("Each decision uses the proposal ratings and previously released outcomes.")
    print("The estimates use medians from up to five similar completed projects per outcome.")
    print("The review score weighs larger delivered size, lower effort and fewer defects equally.")
    print("The cutoffs are relative to past projects and serve as screening rules for budget review.")
    print("Every fifth incoming proposal also goes into a fixed audit set. Its outcomes stay withheld.")
    print()

    for index, row in enumerate(incoming):
        prediction = estimate(history, proposal(row))
        decision, reason = advice(history, prediction)
        details = ""
        if prediction is not None:
            details = " | " + ", ".join(
                f"{prediction[col.at]:,.1f} {labels[col.txt]}" for col in history.y
            )
        print(f"Proposal {row[0]:>2}  {decision:<8} {reason}{details}")

        if index in audit_indices:
            continue
        ezr.addRow(history, row)
        count = len(history.rows)
        if (count - WARMUP) % CHECK_EVERY and count != len(projects) - len(audit):
            continue
        current = audit_snapshot(history, audit)
        change = largest_change(previous, current, history.y)
        checks.append((count, change))
        previous = current
        if change <= TOLERANCE:
            stable_streak += 1
            if stable_streak == STABLE_CHECKS:
                stable_at = count
        else:
            stable_streak = 0
            stable_at = None

    print()
    print("When do the estimates settle?")
    print(f"Track the same {len(audit)} withheld proposals as completed projects accumulate.")
    print("Require every size, effort and defect estimate to move by at most 10%")
    print("for three consecutive checks. For estimates below one, use one as the baseline.")
    for count, change in checks:
        amount = f"{change:.1%}" if change < float("inf") else "unavailable"
        print(f"  {count:>2} completed projects | largest estimate change {amount}")
    if stable_at is None:
        print(f"At {len(history.rows)} completed projects, estimates have yet to meet that stability rule.")
    else:
        print(f"Estimates met the rule at {stable_at} completed projects and held through this replay.")
    print("This check measures how much estimates move as projects are added.")


if __name__ == "__main__":
    main()
