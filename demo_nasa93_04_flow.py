"""Screen NASA software proposals and check whether estimates are settling."""

import csv
from math import isfinite, log2
from pathlib import Path
from statistics import median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
OUTCOMES = ("Effort-", "Defects-")
WARMUP = 20
NEIGHBORS = 5
CHECK_EVERY = 5
TOLERANCE = 0.10
STABLE_CHECKS = 3


def read_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = [name.strip() for name in reader.fieldnames]
        reader.fieldnames = columns
        features = [name for name in columns if not name.endswith(("X", "+", "-"))]
        projects = []
        for record in reader:
            project = {}
            for name in (*features, SIZE, *OUTCOMES):
                value = (record[name] or "").strip()
                if value in {"", "?"}:
                    continue
                if name[0].isupper():
                    value = float(value)
                    if not isfinite(value):
                        continue
                project[name] = value
            projects.append(project)
    return features, projects


def rates(project):
    return tuple(project[name] / project[SIZE] for name in OUTCOMES)


def usable(project):
    return project.get(SIZE, 0) > 0 and all(
        name in project and project[name] >= 0 for name in OUTCOMES
    )


class Review:
    def __init__(self, features, history):
        self.features = features
        self.history = history
        self.ranges = {}
        for name in features:
            if name[0].isupper():
                values = [row[name] for row in history if name in row]
                self.ranges[name] = max(values) - min(values) if values else 0
        self.benchmarks = [quantiles(values, n=4, method="inclusive")
                           for values in zip(*(rates(row) for row in history))]

    def distance(self, proposal, past):
        size_gap = abs(log2(proposal[SIZE]) - log2(past[SIZE]))
        gaps = []
        for name in self.features:
            if name not in proposal:
                continue
            if name not in past:
                gaps.append(1)
            elif name in self.ranges and self.ranges[name]:
                gaps.append(min(1, abs(proposal[name] - past[name]) / self.ranges[name]))
            else:
                gaps.append(float(proposal[name] != past[name]))
        return size_gap + (sum(gaps) / len(gaps) if gaps else 0)

    def screen(self, proposal):
        size = proposal.get(SIZE, 0)
        if size <= 0:
            return "QUESTION", None, "a positive planned code size is needed"

        similar = sorted(self.history, key=lambda past: self.distance(proposal, past))
        typical = tuple(median(values) for values in
                        zip(*(rates(past) for past in similar[:NEIGHBORS])))
        estimates = tuple(value * size for value in typical)
        if not any(name in proposal for name in self.features):
            return "QUESTION", estimates, "project ratings are missing"
        if all(value <= limits[0] for value, limits in zip(typical, self.benchmarks)):
            return "APPROVE", estimates, "both estimates are in the best historical quarter per thousand lines"
        if any(value > limits[2] for value, limits in zip(typical, self.benchmarks)):
            return "REJECT", estimates, "at least one estimate exceeds the historical upper quartile per thousand lines"
        return "QUESTION", estimates, "estimated effort or defects warrant a closer review"


def panel_estimates(review, panel):
    return [review.screen(proposal)[1] for proposal in panel]


def moved(before, after):
    return any(abs(old - new) > TOLERANCE * max(old, new)
               for old, new in zip(before, after))


def main():
    features, projects = read_projects()
    # Spread the held-out proposals across the file and keep them out of training.
    panel = [row for index, row in enumerate(projects, 1)
             if index % 9 == 0 and row.get(SIZE, 0) > 0]
    arrivals = [(index, row) for index, row in enumerate(projects, 1)
                if index % 9 != 0 or row.get(SIZE, 0) <= 0]
    history = []
    for index, (_, row) in enumerate(arrivals):
        if usable(row):
            history.append(row)
        if len(history) == WARMUP:
            arrivals = arrivals[index + 1:]
            break
    if len(history) < WARMUP or not panel or not arrivals:
        print("Too few projects to start the proposal replay and check estimate stability.")
        return

    print("NASA software proposal screening for Morgan")
    print(f"Starting with {WARMUP} completed projects and reserving {len(panel)} "
          "proposals for repeat checks.")
    print("I replay the other proposals in file order, using recorded code size as "
          "planned scope. I estimate staff-months and defects from five similar "
          "completed projects, favoring similar size and ratings.")
    print("The recommendations use historical effort and defects per thousand lines "
          "as screening benchmarks. Each project's actual outcomes enter the history "
          "only after its recommendation. On a live project they would enter when known.")
    print(f"I check the same proposals after every {CHECK_EVERY} additional completed "
          f"projects. A check passes when both estimates stay within {TOLERANCE:.0%} "
          "of the larger of their old and new values for at least 90% of the panel. "
          f"Stability requires {STABLE_CHECKS} full checks in a row.\n")

    review = Review(features, history)
    previous = panel_estimates(review, panel)
    last_check = len(history)
    streak = 0
    stable_at = None

    for position, (number, row) in enumerate(arrivals, 1):
        decision, estimates, reason = review.screen(row)
        forecast = "estimate unavailable"
        if estimates is not None:
            effort, defects = estimates
            forecast = f"{effort:,.1f} staff-months, {defects:,.0f} defects"
        print(f"Proposal {number:2d}  {decision:8s}  {forecast} ({reason}).")

        if usable(row):
            history.append(row)
            review = Review(features, history)
        learned = len(history) - last_check
        final = position == len(arrivals)
        if learned == CHECK_EVERY or (final and learned):
            current = panel_estimates(review, panel)
            changes = sum(moved(before, after) for before, after in zip(previous, current))
            print(f"  With {len(history)} completed projects, {changes} of {len(panel)} "
                  "check proposals moved beyond the tolerance.")
            if changes * 10 > len(panel):
                streak = 0
                stable_at = None
            elif learned == CHECK_EVERY:
                streak += 1
                if streak == STABLE_CHECKS:
                    stable_at = len(history)
            previous = current
            last_check = len(history)

    print("\nHave we seen enough past projects for the estimates to settle?")
    if stable_at is None:
        print(f"No. With {len(history)} completed projects, the estimates have yet "
              "to meet the stability rule through the end of the replay.")
    else:
        print(f"Yes, by this rule. Stability was reached after {stable_at} completed "
              f"projects and held through {len(history)}.")


if __name__ == "__main__":
    main()
