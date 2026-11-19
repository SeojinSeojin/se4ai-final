"""Replay the NASA93 projects as a stream of software proposals."""

import csv
from math import sqrt
from pathlib import Path
from statistics import median


DATA = Path(__file__).with_name("data") / "nasa93dem.csv"
MIN_HISTORY = 10
NEIGHBORS = 5
CHECK_EVERY = 5
TOLERANCE = 0.10
REQUIRED_CHECKS = 3
LABELS = {"Kloc+": "thousand lines of code",
          "Effort-": "staff-months", "Defects-": "defects"}


def load_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.reader(source)
        headers = [name.strip() for name in next(reader)]
        inputs = [name for name in headers if name[-1] not in "X+-"]
        goals = [name for name in headers if name[-1] in "+-"]
        projects = []
        for fields in reader:
            project = {}
            for name, field in zip(headers, fields, strict=True):
                value = field.strip()
                if value == "?":
                    value = None
                elif name[0].isupper():
                    value = float(value)
                project[name] = value
            projects.append(project)
    return inputs, goals, projects


def predict(proposal, history, inputs, goals):
    ranges = {}
    for name in inputs:
        if name[0].isupper():
            values = [row[name] for row in history if row[name] is not None]
            ranges[name] = max(values) - min(values) if values else 0

    def distance(row):
        gaps = []
        for name in inputs:
            left, right = proposal[name], row[name]
            if left is None or right is None:
                continue
            if name in ranges and ranges[name]:
                gap = min(1, abs(left - right) / ranges[name])
            else:
                gap = float(left != right)
            gaps.append(gap * gap)
        # Penalize missing inputs so partial matches cannot look exact.
        return sqrt((sum(gaps) + len(inputs) - len(gaps)) / len(inputs))

    ranked = sorted(((distance(row), row) for row in history), key=lambda pair: pair[0])
    estimates = {}
    for goal in goals:
        known = [(gap, row[goal]) for gap, row in ranked if row[goal] is not None]
        if known:
            cutoff = known[min(NEIGHBORS, len(known)) - 1][0]
            estimates[goal] = median(value for gap, value in known if gap <= cutoff)
    return estimates


def recommendation(estimates, history, goals):
    ranks = {}
    for goal in goals:
        known = [row[goal] for row in history if row[goal] is not None]
        if goal not in estimates or len(known) < MIN_HISTORY:
            return "QUESTION", "too few completed projects with recorded outcomes"
        direction = 1 if goal.endswith("+") else -1
        estimate = direction * estimates[goal]
        ranks[goal] = sum((estimate > direction * value)
                          + 0.5 * (estimate == direction * value)
                          for value in known) / len(known)

    if min(ranks.values()) >= 0.5 and max(ranks.values()) >= 2 / 3:
        return "APPROVE", "all estimates are at least typical and one is in the best third"
    if ranks["Effort-"] <= 1 / 3 and ranks["Defects-"] <= 1 / 3:
        return "REJECT", "both effort and defects are in the worst third"
    if max(ranks.values()) <= 0.5 and min(ranks.values()) <= 1 / 3:
        return "REJECT", "all estimates are typical or worse and one is in the worst third"
    return "QUESTION", "the estimates give mixed results or are close to typical"


def largest_change(reference, current, goals):
    changes = []
    for before, after in zip(reference, current):
        for goal in goals:
            if goal not in before or goal not in after:
                return float("inf")
            a, b = before[goal], after[goal]
            scale = max(abs(a), abs(b))
            changes.append(abs(a - b) / scale if scale else 0)
    return max(changes)


def report_stability(checkpoints, goals):
    print("\nWhen have we seen enough completed projects?")
    print("We re-estimate the same early proposals with distinct input profiles every five completions "
          "and at the end, leaving each proposal's own results out.")
    print("We call the estimates stable when all stay within 10% of the same "
          "baseline for three follow-up checks in a row.")
    baseline_count, baseline = checkpoints[0]
    streak = 0
    confirmed_at = None
    for count, estimates in checkpoints[1:]:
        shift = largest_change(baseline, estimates, goals)
        change = f"{shift:.0%}" if shift != float("inf") else "unavailable"
        print(f"  {count:2d} completed projects | largest change from "
              f"the {baseline_count}-project baseline: {change}")
        if shift <= TOLERANCE:
            streak += 1
            if streak == REQUIRED_CHECKS:
                confirmed_at = count
        else:
            baseline_count, baseline = count, estimates
            streak = 0
            confirmed_at = None

    if confirmed_at is not None:
        print(f"Enough for these sample proposals at {confirmed_at} completed projects. "
              f"The estimates stayed within tolerance through {checkpoints[-1][0]}.")
    else:
        print(f"The estimates have yet to settle by this rule after "
              f"{checkpoints[-1][0]} completed projects.")


def main():
    inputs, goals, projects = load_projects()
    print("Budget recommendations for incoming software proposals")
    print("This replay uses file order and assumes each project's results become "
          "available before the next proposal. Forecasts use only earlier results.")
    print("The comparison favors more delivered code, fewer staff-months and fewer defects.\n")

    history = []
    checkpoints = []
    probes = {}
    for project in projects[:MIN_HISTORY]:
        profile = tuple(project[name] for name in inputs)
        probes.setdefault(profile, project)
    for number, proposal in enumerate(projects, 1):
        if len(history) < MIN_HISTORY:
            decision, reason = "QUESTION", "too few completed projects for a recommendation"
            estimates = {}
        else:
            estimates = predict(proposal, history, inputs, goals)
            decision, reason = recommendation(estimates, history, goals)

        forecast = ", ".join(f"{estimates[goal]:,.1f} {LABELS.get(goal, goal)}"
                             for goal in goals if goal in estimates)
        print(f"Proposal {proposal.get('idX', number)} | {decision} | {reason}"
              + (f" | Estimated {forecast}" if forecast else ""))

        history.append(proposal)
        if number >= MIN_HISTORY and (number % CHECK_EVERY == 0 or number == len(projects)):
            estimates = [predict(probe, [row for row in history if row is not probe],
                                 inputs, goals) for probe in probes.values()]
            checkpoints.append((number, estimates))

    if checkpoints:
        report_stability(checkpoints, goals)
    else:
        print("\nToo few completed projects to check whether estimates have settled.")


if __name__ == "__main__":
    main()
