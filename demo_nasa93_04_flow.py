"""Replay NASA93 as a stream of proposal reviews and completed projects."""

import csv
import math
from collections import Counter, deque
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
INITIAL_PROJECTS = 20
PEERS = 9
STABILITY_UPDATES = 10
TOLERANCE = 0.10
SIZE = "Kloc+"
OUTCOMES = ("Effort-", "Defects-")


def read_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source, skipinitialspace=True)
        drivers = tuple(name for name in reader.fieldnames if not name.endswith(("X", "+", "-")))
        projects = []
        for row in reader:
            project = {}
            for name in (*drivers, SIZE, *OUTCOMES):
                value = row[name].strip()
                project[name] = (
                    None if value in {"?", ""}
                    else float(value) if name[0].isupper() else value
                )
            projects.append(project)
    return drivers, projects


class Review:
    def __init__(self, drivers, initial):
        self.drivers = drivers
        self.history = []
        for project in initial:
            self.learn(project)
        rates = [
            sorted(project[outcome] / project[SIZE] for project in self.history)
            for outcome in OUTCOMES
        ]
        self.low = tuple(values[(len(values) - 1) // 4] for values in rates)
        self.high = tuple(values[3 * (len(values) - 1) // 4] for values in rates)
        self.spans = {}
        for name in drivers:
            if name[0].isupper():
                values = [p[name] for p in initial if p[name] is not None]
                self.spans[name] = max(values) - min(values) if values else 0

    def learn(self, project):
        if (project[SIZE] is not None and project[SIZE] > 0
                and all(project[outcome] is not None for outcome in OUTCOMES)):
            self.history.append(project)

    def distance(self, proposal, past):
        differences = []
        for name in self.drivers:
            a, b = proposal[name], past[name]
            if a is None:
                continue
            span = self.spans.get(name, 0)
            differences.append(
                1 if b is None else min(1, abs(a - b) / span) if span else a != b
            )
        driver_distance = sum(differences) / len(differences) if differences else 1
        size_distance = abs(math.log2(proposal[SIZE] / past[SIZE]))
        return size_distance + driver_distance

    def estimate(self, proposal):
        size = proposal[SIZE]
        if size is None or size <= 0 or not any(
            proposal[name] is not None for name in self.drivers
        ):
            return "QUESTION", None, "planned size or project ratings are missing"
        comparable = [past for past in self.history if 0.25 <= past[SIZE] / size <= 4]
        if len(comparable) < PEERS:
            return "QUESTION", None, f"only {len(comparable)} past projects within a factor of four in size"
        peers = sorted(comparable, key=lambda past: self.distance(proposal, past))[:PEERS]
        rates = tuple(median(past[outcome] / past[SIZE] for past in peers) for outcome in OUTCOMES)
        estimates = tuple(rate * size for rate in rates)
        if all(rate <= cutoff for rate, cutoff in zip(rates, self.low)):
            return "APPROVE", estimates, "both rates are in the favorable range"
        if any(rate > cutoff for rate, cutoff in zip(rates, self.high)):
            return "REJECT", estimates, "at least one rate exceeds the high-risk cutoff"
        return "QUESTION", estimates, "review the cost and quality assumptions"


def steady(window):
    """Require every monitored estimate to stay within one narrow range."""
    for snapshots in zip(*window):
        if len({action for action, _, _ in snapshots}) != 1:
            return False
        estimates = [values for _, values, _ in snapshots]
        if any(values is None for values in estimates):
            return False
        for values in zip(*estimates):
            if max(values) - min(values) > TOLERANCE * values[0]:
                return False
    return True


def main():
    drivers, projects = read_projects()
    initial = projects[:INITIAL_PROJECTS]
    review = Review(drivers, initial)
    # Fix the reference proposals before the replay so the same inputs are
    # compared after every update. Cover the size range with supported cases.
    supported = sorted(
        (p for p in initial if review.estimate(p)[1] is not None),
        key=lambda p: p[SIZE],
    )
    probes = [supported[len(supported) * q // 4] for q in (1, 2, 3)] if supported else []
    window = deque([[review.estimate(p) for p in probes]], maxlen=STABILITY_UPDATES + 1)
    first_steady = current_steady = None
    counts = Counter()

    print("NASA93 budget review")
    print(f"Start with {len(review.history)} completed projects, then replay proposals in file order.")
    print("Treat recorded code size as the planned size. Each decision uses only size,")
    print("project ratings and earlier completed projects. Reveal actual effort and defects afterward.")
    print(f"Estimates use the median effort and defect rates from the {PEERS} closest past projects.")
    print("With no budget or defect limits supplied, use the starting projects' rate quartiles.")
    print("Approve when both rates are at or below their lower quartiles. Reject when either")
    print("exceeds its upper quartile. Question the rest, including proposals with too few peers.")
    print("Both rates are measured per 1,000 lines of code. Larger size alone earns no credit.\n")

    for number, project in enumerate(projects[INITIAL_PROJECTS:], INITIAL_PROJECTS + 1):
        action, estimates, reason = review.estimate(project)
        counts[action] += 1
        forecast = (
            f"{estimates[0]:,.1f} staff-months, {estimates[1]:,.0f} defects"
            if estimates is not None else "estimate unavailable"
        )
        print(f"Proposal {number:02d} — {action} | {forecast} | {reason}")
        previous_count = len(review.history)
        review.learn(project)
        if len(review.history) == previous_count:
            continue
        window.append([review.estimate(p) for p in probes])
        if probes and len(window) == window.maxlen and steady(window):
            if current_steady is None:
                current_steady = len(review.history)
            if first_steady is None:
                first_steady = current_steady
        else:
            current_steady = None

    print(f"\nDecisions: {counts['APPROVE']} approve, {counts['QUESTION']} question, "
          f"{counts['REJECT']} reject.")
    print(f"Estimates count as steady when, over {STABILITY_UPDATES} completed-project updates,")
    print(f"both estimates for each of {len(probes)} fixed reference proposals stay within a")
    print(f"{TOLERANCE:.0%} range of the starting estimate and the decisions stay the same.")
    if current_steady is None:
        print(f"After {len(review.history)} completed projects, the estimates have yet to show sustained stability.")
    else:
        print(f"The current steady stretch was confirmed at {current_steady} completed projects "
              f"and held through {len(review.history)}.")
    if first_steady is not None and first_steady != current_steady:
        print(f"The rule was first met at {first_steady} completed projects. Later updates broke that stretch.")


if __name__ == "__main__":
    main()
