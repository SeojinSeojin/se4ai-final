"""Replay NASA software proposals and check how estimates change with experience."""

import csv
from collections import Counter
from pathlib import Path
from statistics import median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
MIN_HISTORY = 10
NEIGHBORS = 5
MAX_DISTANCE = 0.5
PROBE_COUNT = 10
CHECKPOINT_STEP = 10
STABILITY_LIMIT = 0.10
STABILITY_STREAK = 3
CLIENT_LABELS = {
    "Kloc+": "thousand lines of code",
    "Effort-": "staff-months",
    "Defects-": "defects",
}


def read_projects(path):
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.reader(source)
        names = [name.strip() for name in next(reader)]
        inputs = [i for i, name in enumerate(names) if name[-1] not in "X+-"]
        goals = [i for i, name in enumerate(names) if name[-1] in "+-"]
        projects = []
        for row in reader:
            values = []
            for name, cell in zip(names, row):
                cell = cell.strip()
                if cell in ("", "?") or name.endswith("X"):
                    values.append(None)
                elif name[0].isupper():
                    values.append(float(cell))
                else:
                    values.append(cell)
            projects.append(tuple(values))
    return names, inputs, goals, projects


class Estimates:
    def __init__(self, names, inputs, goals, history):
        self.inputs = inputs
        self.goals = goals
        self.history = history
        self.ranges = {}
        for i in inputs:
            if names[i][0].isupper():
                values = [row[i] for row in history if row[i] is not None]
                if values:
                    self.ranges[i] = min(values), max(values)

    def distance(self, proposal, project):
        gaps = []
        for i in self.inputs:
            left, right = proposal[i], project[i]
            if left is None or right is None:
                gaps.append(1.0)
            elif i in self.ranges:
                low, high = self.ranges[i]
                gaps.append(min(1.0, abs(left - right) / (high - low))
                            if high > low else float(left != right))
            else:
                gaps.append(float(left != right))
        return sum(gaps) / len(gaps)

    def predict(self, proposal):
        distances = sorted(
            (self.distance(proposal, row), index)
            for index, row in enumerate(self.history)
        )
        predictions = []
        for i in self.goals:
            observed = [(distance, self.history[index][i])
                        for distance, index in distances
                        if self.history[index][i] is not None]
            if len(observed) < NEIGHBORS:
                return None
            cutoff = observed[NEIGHBORS - 1][0]
            if cutoff > MAX_DISTANCE:
                return None
            # Include ties so the choice does not depend on CSV row order.
            predictions.append(median(value for distance, value in observed
                                      if distance <= cutoff))
        return tuple(predictions)


def decide(names, goals, history, predictions):
    if predictions is None:
        return "QUESTION", "too few comparable completed projects"
    all_favorable = True
    risks = []
    for i, forecast in zip(goals, predictions):
        values = [row[i] for row in history if row[i] is not None]
        _, middle, upper = quantiles(values, n=4, method="inclusive")
        maximize = names[i].endswith("+")
        all_favorable &= forecast >= middle if maximize else forecast <= middle
        if not maximize and forecast > upper:
            risks.append(CLIENT_LABELS.get(names[i], names[i]))
    if risks:
        return "REJECT", "above the historical 75th percentile for " + " and ".join(risks)
    if all_favorable:
        return "APPROVE", "meets all three historical median benchmarks"
    return "QUESTION", "misses at least one historical median benchmark"


def show_stability(names, inputs, goals, projects):
    training, probes = projects[:-PROBE_COUNT], projects[-PROBE_COUNT:]
    sizes = list(range(MIN_HISTORY, len(training), CHECKPOINT_STEP)) + [len(training)]
    print("\nWhen do the estimates settle?")
    print(f"Replay the same {len(probes)} reserved proposal profiles at each checkpoint.")
    print("Call estimates stable when every forecast changes by at most 10% "
          "for three consecutive checkpoints, relative to the previous forecast, with a minimum baseline of one unit.")
    previous = None
    streak = 0
    stable_since = None
    for size in sizes:
        model = Estimates(names, inputs, goals, training[:size])
        current = [model.predict(proposal) for proposal in probes]
        if previous is None or None in previous or None in current:
            print(f"  {size:2} completed projects | no full comparison yet")
            streak = 0
        else:
            change = max(abs(new - old) / max(abs(old), 1.0)
                         for before, after in zip(previous, current)
                         for old, new in zip(before, after))
            print(f"  {size:2} completed projects | largest change {change:6.1%}")
            streak = streak + 1 if change <= STABILITY_LIMIT else 0
        if streak == STABILITY_STREAK:
            stable_since = size
        elif streak == 0:
            stable_since = None
        previous = current

    if stable_since is None:
        print(f"Bottom line: The estimates had yet to settle at {len(training)} "
              "completed projects, the largest history tested.")
    else:
        print(f"Bottom line: The estimates passed the stability check at "
              f"{stable_since} completed projects and stayed within tolerance "
              f"through {len(training)}.")


def main():
    names, inputs, goals, projects = read_projects(DATA)
    print("NASA software budget decisions")
    print("Proposals arrive in CSV order. Each decision uses only earlier projects, "
          "assuming their outcomes are available by the next arrival.")
    print("Forecasts use at least five similar completed projects. "
          "Decisions use historical benchmarks as provisional budget rules.")
    print("The benchmarks reward more delivered code and favor lower effort and fewer defects.\n")
    decisions = Counter()
    for index, proposal in enumerate(projects):
        if index < MIN_HISTORY:
            predictions = None
            decision, reason = "QUESTION", "waiting for ten completed projects"
        else:
            history = projects[:index]
            predictions = Estimates(names, inputs, goals, history).predict(proposal)
            decision, reason = decide(names, goals, history, predictions)
        decisions[decision] += 1
        forecast = ""
        if predictions is not None:
            forecast = " | " + ", ".join(
                f"{value:,.1f} {CLIENT_LABELS.get(names[i], names[i])}"
                for i, value in zip(goals, predictions)
            )
        print(f"Proposal {index + 1:2} | {decision:8} | {reason}{forecast}")
    print("\nDecision totals | " + " | ".join(
        f"{decisions[label]} {label.lower()}" for label in ("APPROVE", "QUESTION", "REJECT")
    ))
    show_stability(names, inputs, goals, projects)


if __name__ == "__main__":
    main()
