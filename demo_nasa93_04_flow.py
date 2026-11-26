"""Replay NASA93 proposals and audit how much their estimates change."""

import csv
from collections import Counter
from math import log
from pathlib import Path
from statistics import median, quantiles

DATA = Path(__file__).with_name("data") / "nasa93dem.csv"
SIZE = "Kloc+"
OUTCOMES = ("Effort-", "Defects-")
NEIGHBORS = 7
MIN_HISTORY = 10
PROBES = 10
CHECK_EVERY = 5
TOLERANCE = 0.10
STEADY_CHECKS = 3


def read_projects():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        ratings = tuple(name for name in reader.fieldnames
                        if not name.endswith(("X", "+", "-")))
        projects = []
        for row in reader:
            values = {}
            for name, raw in row.items():
                raw = raw.strip()
                if not name.endswith("X"):
                    values[name] = (None if raw in ("", "?") else
                                    float(raw) if name[0].isupper() else raw)
            projects.append((row["idX"].strip(), values))
    return ratings, projects


class Estimator:
    def __init__(self, ratings):
        self.ratings = ratings
        self.history = []
        self.benchmarks = ()

    def learn(self, project):
        size = project[SIZE]
        if size is None or size <= 0 or any(project[key] is None for key in OUTCOMES):
            return
        rates = tuple(project[key] / size for key in OUTCOMES)
        self.history.append((project, rates))
        if len(self.history) >= MIN_HISTORY:
            self.benchmarks = tuple(
                quantiles(series, n=4, method="inclusive")[1:]
                for series in zip(*(rates for _, rates in self.history))
            )

    def advise(self, proposal):
        if not self.benchmarks:
            return "Question", None, "fewer than 10 completed projects with usable outcomes"
        size = proposal[SIZE]
        if size is None or size <= 0:
            return "Question", None, "a positive planned code size is needed"

        matches = []
        for past, rates in self.history:
            pairs = [(proposal[key], past[key]) for key in self.ratings
                     if proposal[key] is not None and past[key] is not None]
            if len(pairs) * 2 < len(self.ratings):
                continue
            mismatch = sum(a != b for a, b in pairs) / len(pairs)
            # A doubling in size carries the same penalty as all ratings differing.
            distance = abs(log(size / past[SIZE], 2)) + mismatch
            matches.append((distance, rates))
        if len(matches) < NEIGHBORS:
            return "Question", None, "too few past projects share enough proposal ratings"

        matches.sort(key=lambda match: match[0])
        rates = tuple(median(series)
                      for series in zip(*(rates for _, rates in matches[:NEIGHBORS])))
        estimates = tuple(rate * size for rate in rates)
        labels = ("staff-months per thousand lines", "defects per thousand lines")
        high = [label for rate, (_, upper), label in zip(rates, self.benchmarks, labels)
                if rate > upper]
        if high:
            return "Reject", estimates, "above the historical upper quartile for " + " and ".join(high)
        if all(rate <= middle for rate, (middle, _) in zip(rates, self.benchmarks)):
            return "Approve", estimates, "both rates at or below their historical medians"
        return "Question", estimates, "at least one rate above its historical median"


def compare(anchor, current):
    """Measure the largest change from the start of a candidate steady period."""
    if any(old is None or new is None for (_, old), (_, new) in zip(anchor, current)):
        return None, False
    largest = 0.0
    for (_, old), (_, new) in zip(anchor, current):
        for before, after in zip(old, new):
            scale = max(abs(before), abs(after))
            if scale:
                largest = max(largest, abs(after - before) / scale)
    return largest, all(a == b for (a, _), (b, _) in zip(anchor, current))


def stability_report(checkpoints):
    print("\nWhen did the estimates settle?")
    print(f"Every {CHECK_EVERY} arrivals and at the end, we re-estimate the first "
          f"{PROBES} proposal profiles using the accumulated history.")
    print("A steady period requires three successive checks with the same decisions")
    print("and estimates within 10% of the starting check, measured against the larger")
    print("of the two estimates. These checks measure stability on those profiles.")
    anchor = None
    streak = 0
    stable_at = None
    last_steady = None
    for seen, learned, current in checkpoints:
        if anchor is None:
            anchor = current
            print(f"  After {learned} completed projects (arrival {seen}): starting check.")
            continue
        change, same_decisions = compare(anchor, current)
        if change is None:
            result = "some estimates unavailable"
        else:
            decisions = "decisions unchanged" if same_decisions else "at least one decision changed"
            result = f"largest estimate change {change:.1%}, {decisions}"
        print(f"  After {learned} completed projects (arrival {seen}): {result}.")
        if change is not None and change <= TOLERANCE and same_decisions:
            streak += 1
            if streak == STEADY_CHECKS:
                stable_at = learned
                last_steady = learned
        else:
            anchor = current
            streak = 0
            stable_at = None

    learned = checkpoints[-1][1] if checkpoints else 0
    if stable_at is None:
        if last_steady is not None:
            print(f"The estimates met the rule at {last_steady} completed projects, "
                  "then moved outside it.")
        print(f"No steady period held through the final check after {learned} completed projects.")
    else:
        print(f"The estimates met the rule after {stable_at} completed projects "
              f"and held through the final check at {learned}.")


def main():
    ratings, projects = read_projects()
    estimator = Estimator(ratings)
    print("NASA93 proposal review")
    print("Historical projects arrive in file order. We treat code size as planned scope")
    print("and reveal effort and defect outcomes only after issuing each decision.")
    print("The estimates use the median rates of seven projects with similar scope and ratings.")
    print("Defect figures are estimates. Decisions screen relative cost and defect risk")
    print("using past rates per thousand lines of code, with no fixed budget or defect cap.\n")

    probes = [project for _, project in projects[:PROBES]]
    decisions = Counter()
    checkpoints = []
    for seen, (project_id, project) in enumerate(projects, 1):
        decision, estimates, reason = estimator.advise(project)
        decisions[decision] += 1
        figures = (f"{estimates[0]:,.1f} staff-months, {estimates[1]:,.0f} estimated defects"
                   if estimates is not None else "estimate unavailable")
        print(f"Project {project_id}: {decision}. {figures}. Reason: {reason}.")
        estimator.learn(project)
        if seen >= PROBES and (seen % CHECK_EVERY == 0 or seen == len(projects)):
            current = [estimator.advise(probe)[:2] for probe in probes]
            checkpoints.append((seen, len(estimator.history), current))

    print(f"\nReviewed {len(projects)} proposals: {decisions['Approve']} approved, "
          f"{decisions['Question']} questioned, {decisions['Reject']} rejected.")
    stability_report(checkpoints)


if __name__ == "__main__":
    main()
