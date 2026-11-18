"""Replay NASA software proposals and track the stability of their estimates."""

import csv
from pathlib import Path
from statistics import median, quantiles

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
WARMUP = 15
NEIGHBORS = 7
WINDOW = 10
TOLERANCE = 0.10
LABELS = {
    "Kloc+": "size (thousand lines of code)",
    "Effort-": "effort (staff-months)",
    "Defects-": "defects",
}
RISKS = ("Effort-", "Defects-")


def read_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        features = [
            name for name in reader.fieldnames if not name.endswith(("X", "+", "-"))
        ]
        goals = [name for name in reader.fieldnames if name.endswith(("+", "-"))]
        projects = []
        for row in reader:
            project = {}
            for name, raw in row.items():
                value = raw.strip()
                project[name] = (
                    None if value in ("", "?")
                    else float(value) if name[0].isupper()
                    else value
                )
            projects.append(project)

    # The year is replay metadata only. Stable sorting preserves CSV order for ties.
    projects.sort(key=lambda row: (row["YearX"] is None, row["YearX"] or 0))
    return projects, features, goals


def predict(proposal, history, features, goals):
    if len(history) < NEIGHBORS:
        return {}

    spans = {}
    for name in features:
        if name[0].isupper():
            observed = [row[name] for row in history if row[name] is not None]
            spans[name] = max(observed) - min(observed) if observed else 0

    def distance(project):
        differences = []
        for name in features:
            left, right = proposal[name], project[name]
            if left is None or right is None:
                continue
            if name in spans and spans[name]:
                differences.append(min(1, abs(left - right) / spans[name]))
            else:
                differences.append(float(left != right))
        if not differences:
            return float("inf"), 0
        return sum(differences) / len(differences), -len(differences)

    ranked = sorted((distance(row), index, row) for index, row in enumerate(history))
    estimates = {}
    for goal in goals:
        outcomes = [
            row[goal] for (gap, _), _, row in ranked
            if gap != float("inf") and row[goal] is not None
        ]
        if len(outcomes) >= NEIGHBORS:
            estimates[goal] = median(outcomes[:NEIGHBORS])
    return estimates


def decision(estimates, limits):
    if limits is None or any(goal not in estimates for goal in RISKS):
        return "QUESTION", "too little comparable project history"
    high = [LABELS[goal] for goal in RISKS if estimates[goal] >= limits[goal][1]]
    if high:
        return "REJECT", "high expected " + " and ".join(high)
    if all(estimates[goal] <= limits[goal][0] for goal in RISKS):
        return "APPROVE", "both estimates are in the low-risk band"
    return "QUESTION", "review the budget and quality plan"


def report_stability(snapshots, goals, probe_count):
    print("\nWhen did the estimates settle?")
    print(
        f"After each completion, re-estimate the same {probe_count} sample proposals. "
        f"Over {WINDOW} consecutive updates, each estimate must vary by at most "
        f"{TOLERANCE:.0%} of its median for that window."
    )
    stable_since = None
    latest = {}
    for end in range(WINDOW, len(snapshots) + 1):
        window = snapshots[end - WINDOW:end]
        latest = {}
        for goal in goals:
            changes = []
            for probe in range(probe_count):
                values = [predictions[probe].get(goal) for _, predictions in window]
                if any(value is None for value in values):
                    break
                spread = max(values) - min(values)
                center = abs(median(values))
                changes.append(spread / center if center else float("inf") if spread else 0)
            if len(changes) == probe_count:
                latest[goal] = max(changes)
        if len(latest) == len(goals) and all(change <= TOLERANCE for change in latest.values()):
            if stable_since is None:
                stable_since = window[-1][0]
        else:
            stable_since = None

    completed = snapshots[-1][0] if snapshots else 0
    if stable_since is None:
        print(f"Still changing. Stability was not established after {completed} completed projects.")
    else:
        print(
            f"Stability was first confirmed at {stable_since} completed projects "
            f"and held through project {completed}."
        )
    if latest:
        print("Largest swings in the final window")
        for goal, change in latest.items():
            print(f"  {LABELS[goal]}: {change:.1%}")


def main():
    projects, features, goals = read_projects()

    print("NASA software proposals | budget and quality review")
    print(
        "Proposals arrive in recorded year order, with file order within a year. "
        "This replay assumes each outcome becomes available before the next proposal."
    )
    print(
        f"The first {WARMUP} projects set the office's review bands. "
        "Approve when both risk estimates are at or below their historical lower quartiles. "
        "Reject when either reaches its upper quartile. Question the rest."
    )
    print("Each estimate uses the median outcome of seven similar completed projects.\n")

    # Use the first five post-calibration proposal profiles as a fixed panel.
    probes = []
    history = []
    snapshots = []
    limits = None
    for proposal in projects:
        if len(history) == WARMUP:
            limits = {}
            for goal in RISKS:
                values = [row[goal] for row in history if row[goal] is not None]
                if len(values) >= 4:
                    low, _, high = quantiles(values, n=4, method="inclusive")
                    limits[goal] = low, high
            if len(limits) != len(RISKS):
                limits = None
            else:
                for goal, (low, high) in limits.items():
                    print(f"  {LABELS[goal]}: low at {low:,.1f}, high at {high:,.1f}")

        estimates = predict(proposal, history, features, goals)
        verdict, reason = decision(estimates, limits)
        details = ", ".join(
            f"{LABELS[goal]} {estimates[goal]:,.1f}" if goal in estimates
            else f"{LABELS[goal]} unavailable"
            for goal in goals
        )
        year = f"{proposal['YearX']:.0f}" if proposal["YearX"] is not None else "year unknown"
        print(f"Project {proposal['idX']} ({year}) | {verdict} | {reason} | {details}")

        if len(history) >= WARMUP and len(probes) < 5:
            probes.append({name: proposal[name] for name in features})
        history.append(proposal)
        if len(probes) == 5:
            snapshots.append(
                (len(history), [predict(probe, history, features, goals) for probe in probes])
            )

    report_stability(snapshots, goals, len(probes))


if __name__ == "__main__":
    main()
