"""Illustrate budget and quality changes using comparable NASA93 projects."""

import csv
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from statistics import median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
BUDGET = 1000
PEERS = 5
SIZE = "Kloc+"
EFFORT = "Effort-"
DEFECTS = "Defects-"
ACTIONS = {
    "pmat": "process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
}
LEVELS = ("vl", "l", "n", "h", "vh", "xh")
LABELS = ("very low", "low", "nominal", "high", "very high", "extra high")


def load_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        inputs = [
            name for name in reader.fieldnames if not name.endswith(("X", "+", "-"))
        ]
        projects = []
        for raw in reader:
            row = {}
            for name, value in raw.items():
                value = value.strip()
                row[name] = (
                    None if value in ("", "?")
                    else float(value) if name[0].isupper()
                    else value
                )
            if row[SIZE] and row[SIZE] > 0 and all(
                row[name] is not None for name in (EFFORT, DEFECTS)
            ):
                projects.append(row)
    return inputs, projects


@dataclass
class Estimate:
    effort: float
    defect_density: float
    peers: tuple


class Comparison:
    def __init__(self, case, projects, inputs):
        self.case = case
        self.size = case[SIZE]
        self.history = [
            row for row in projects
            if row["idX"] != case["idX"] and self.size / 2 <= row[SIZE] <= self.size * 2
        ]
        self.inputs = inputs
        self.spans = {}
        for name in inputs:
            if name[0].isupper():
                values = [row[name] for row in self.history if row[name] is not None]
                self.spans[name] = max(values) - min(values) if values else 0

    def estimate(self, profile):
        def distance(row):
            gaps = []
            for name in self.inputs:
                a, b = profile[name], row[name]
                span = self.spans.get(name, 0)
                if a is None or b is None:
                    gaps.append(1)
                elif span:
                    gaps.append(min(1, abs(a - b) / span))
                else:
                    gaps.append(int(a != b))
            size_gap = abs(row[SIZE] - self.size) / max(row[SIZE], self.size)
            return sum(gaps), size_gap, row["idX"]

        peers = sorted(self.history, key=distance)[:PEERS]
        return Estimate(
            self.size * median(row[EFFORT] / row[SIZE] for row in peers),
            median(row[DEFECTS] / row[SIZE] for row in peers),
            tuple(row["idX"] for row in peers),
        )

    def options(self):
        # Test every subset of the upgrades suggested by each comparable project.
        seen = set()
        for row in self.history:
            changes = []
            for name in ACTIONS:
                old, new = self.case[name], row[name]
                if old in LEVELS and new in LEVELS:
                    start, end = LEVELS.index(old), LEVELS.index(new)
                    if end > start:
                        changes.append((name, start, end))
            for count in range(1, len(changes) + 1):
                for subset in combinations(changes, count):
                    if subset in seen:
                        continue
                    seen.add(subset)
                    profile = self.case | {name: LEVELS[end] for name, _, end in subset}
                    yield subset, self.estimate(profile)


def recommend(comparison, goal, qualifies, cost):
    options = [
        (changes, estimate) for changes, estimate in comparison.options()
        if qualifies(estimate)
    ]
    if not options:
        print(f"  None of the tested upgrades reaches {goal} at the planned size.")
        return
    changes, estimate = min(options, key=lambda option: cost(*option))
    print("  Recommended changes")
    for name, start, end in changes:
        print(f"    Raise {ACTIONS[name]} from {LABELS[start]} to {LABELS[end]}.")
    steps = sum(end - start for _, start, end in changes)
    print(f"  Total rating steps: {steps}.")
    print(f"  Revised estimate: {estimate.effort:,.1f} staff-months and "
          f"{estimate.defect_density:.1f} recorded defects per 1,000 lines.")
    print(f"  Historical comparisons: {', '.join(estimate.peers)}.")


def main():
    inputs, projects = load_projects()
    proposal = Comparison(next(row for row in projects if row["idX"] == "67"),
                          projects, inputs)
    quality = Comparison(max(projects, key=lambda row: row[DEFECTS] / row[SIZE]),
                         projects, inputs)
    print("NASA93 decision examples for Morgan")
    print("Each estimate uses the median rate from five completed projects with similar")
    print("ratings and between half and twice the planned code size. Each example")
    print("project is held out of its own comparison. Planned code size stays fixed.")
    print("The search tests upgrades found among those historical projects, individually")
    print("and in combinations drawn from the same project.")
    print("One rating step counts as one unit of change. This is a cost proxy because")
    print("NASA93 gives no prices for staffing, training, tools, or process changes.")

    baseline = proposal.estimate(proposal.case)
    print(f"\n1. Bring proposal {proposal.case['idX']} within budget")
    print(f"  At {proposal.size:g} thousand lines, the current estimate is "
          f"{baseline.effort:,.1f} staff-months.")
    print(f"  Assumed budget: {BUDGET:,} staff-months.")
    print("  Smallest means changing the fewest ratings, then taking the fewest steps.")
    if baseline.effort > BUDGET:
        recommend(proposal, "the budget", lambda estimate: estimate.effort <= BUDGET,
                  lambda changes, estimate: (
                      len(changes), sum(end - start for _, start, end in changes),
                      estimate.effort, changes,
                  ))
    else:
        print("  The current estimate fits the budget.")

    baseline = quality.estimate(quality.case)
    target = quantiles([row[DEFECTS] / row[SIZE] for row in quality.history], n=4,
                       method="inclusive")[0]
    print(f"\n2. Match the best quality results for project {quality.case['idX']}")
    observed = quality.case[DEFECTS] / quality.size
    print(f"  The project's actual rate was {observed:.1f} recorded defects per "
          "1,000 lines, the highest in the file.")
    print("  Cheapest means the fewest total rating steps.")
    print(f"  Current estimate: {baseline.defect_density:.1f} recorded defects per "
          f"1,000 lines. The best quarter of similarly sized projects is at "
          f"{target:.1f} or fewer.")
    if baseline.defect_density > target:
        recommend(quality, "the quality benchmark",
                  lambda estimate: estimate.defect_density <= target,
                  lambda changes, estimate: (
                      sum(end - start for _, start, end in changes), len(changes),
                      estimate.effort, changes,
                  ))
    else:
        print("  The current ratings already meet the estimated quality benchmark.")
    print("\nThese estimates reflect historical associations. Review the proposed")
    print("changes and their actual costs before committing staff or funds.")


if __name__ == "__main__":
    main()
