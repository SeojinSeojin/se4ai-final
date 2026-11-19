"""Replay budget decisions and track when effort and defect estimates settle."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median, quantiles


DATA = Path(__file__).with_name("data") / "nasa93dem.csv"
OUTCOMES = ("Effort-", "Defects-")
WARMUP = 20
PANEL_SIZE = 10
NEIGHBORS = 5
TOLERANCE = 0.10
QUIET_UPDATES = 3


def parse_value(name, raw):
    if raw is None:
        return None
    value = str(raw).strip()
    if value in {"", "?"}:
        return None
    if name[0].isupper():
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    return value


def read_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        fields = [name for name in reader.fieldnames if not name.endswith(("X", "+", "-"))]
        projects = []
        for row_number, row in enumerate(reader, start=1):
            profile = tuple(parse_value(name, row[name]) for name in fields)
            outcomes = tuple(parse_value(name, row[name]) for name in OUTCOMES)
            # Ignored columns serve only as a display label and a replay clock.
            label = f'project {row["idX"]} (record {row_number})'
            projects.append((int(row["YearX"]), label, profile, outcomes))
    return fields, sorted(projects, key=lambda project: project[0])


class BudgetModel:
    def __init__(self, fields, initial_history):
        self.fields = fields
        self.history = []
        self.learn(initial_history)
        quartiles = [quantiles(values, n=4, method="inclusive")
                     for values in zip(*(outcomes for _, outcomes in self.history))]
        self.approve_limits = tuple(cuts[1] for cuts in quartiles)
        self.reject_limits = tuple(cuts[2] for cuts in quartiles)

    def learn(self, projects):
        self.history.extend((profile, outcomes) for _, _, profile, outcomes in projects
                            if None not in outcomes)

    def estimate(self, profile):
        ranges = {}
        for index, name in enumerate(self.fields):
            if name[0].isupper():
                values = [past[index] for past, _ in self.history if past[index] is not None]
                ranges[index] = max(values) - min(values) if values else 0

        matches = []
        for past, outcomes in self.history:
            gaps = []
            for index, (current, previous) in enumerate(zip(profile, past)):
                if current is None or previous is None:
                    continue
                if ranges.get(index):
                    gaps.append(min(1, abs(current - previous) / ranges[index]))
                else:
                    gaps.append(float(current != previous))
            if len(gaps) * 2 >= len(self.fields):
                matches.append((sum(gaps) / len(gaps), outcomes))
        if len(matches) < NEIGHBORS:
            return None
        matches.sort(key=lambda match: match[0])
        cutoff = matches[NEIGHBORS - 1][0]
        if cutoff > 0.5:
            return None
        return tuple(median(values) for values in
                     zip(*(outcomes for distance, outcomes in matches if distance <= cutoff)))

    def decision(self, estimate):
        if estimate is None:
            return "QUESTION"
        if any(value > limit for value, limit in zip(estimate, self.reject_limits)):
            return "REJECT"
        if all(value <= limit for value, limit in zip(estimate, self.approve_limits)):
            return "APPROVE"
        return "QUESTION"


def describe(estimate):
    if estimate is None:
        return "too few comparable past projects"
    effort, defects = estimate
    return f"{effort:,.1f} staff-months, {defects:,.0f} defects"


def show_decision(model, label, profile):
    estimate = model.estimate(profile)
    detail = describe(estimate) if estimate is None else f"estimated {describe(estimate)}"
    print(f"{label}: {model.decision(estimate)} ({detail})")


def within_tolerance(baseline, current):
    return all(old is not None and new is not None
               and all(abs(b - a) <= TOLERANCE * abs(a) for a, b in zip(old, new))
               for old, new in zip(baseline, current))


def replay(fields, projects):
    history, panel = projects[:-PANEL_SIZE], projects[-PANEL_SIZE:]
    model = BudgetModel(fields, history[:WARMUP])
    print("Should I approve this proposal?")
    print(f"First {WARMUP} projects establish demo benchmarks in place of program budget and quality limits. Replay follows recorded year.")
    print("Outcomes from one year become available before the next year's decisions.")
    print(f"APPROVE if both estimates are at or below the historical medians "
          f"({describe(model.approve_limits)}).")
    print(f"REJECT if either exceeds its upper-quartile benchmark "
          f"({describe(model.reject_limits)}).")
    print("QUESTION in between or when fewer than five sufficiently similar projects are available.")
    print("Estimates use proposal ratings and historical outcomes. Delivered code size is omitted "
          "because the file gives no planned size.")
    print()

    baseline = [model.estimate(profile) for _, _, profile, _ in panel]
    quiet = 0
    settled_at = None
    years = sorted({year for year, _, _, _ in history[WARMUP:]})
    for year in years:
        arrivals = [project for project in history[WARMUP:] if project[0] == year]
        for _, project_id, profile, _ in arrivals:
            show_decision(model, f"{year} {project_id}", profile)
        before = len(model.history)
        model.learn(arrivals)
        if len(model.history) == before:
            continue
        estimates = [model.estimate(profile) for _, _, profile, _ in panel]
        if within_tolerance(baseline, estimates):
            quiet += 1
            if quiet == QUIET_UPDATES:
                settled_at = len(model.history)
        else:
            baseline = estimates
            quiet = 0
            settled_at = None

    for year, project_id, profile, _ in panel:
        show_decision(model, f"{year} {project_id}", profile)

    print("\nHave I seen enough past projects for the estimates to settle?")
    print(f"I checked the same {len(panel)} held-out proposals after each year of new outcomes. "
          f"Both estimates for every proposal must stay within {TOLERANCE:.0%} of their "
          f"starting values for {QUIET_UPDATES} updates in a row.")
    if settled_at is None:
        print(f"The estimates had yet to settle after {len(model.history)} completed projects. "
              f"The latest stretch lasted {quiet} consecutive updates.")
    else:
        print(f"The estimates met that rule at {settled_at} completed projects and "
              f"held through {len(model.history)}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal", type=json.loads, metavar="JSON",
                        help="score a new proposal using the CSV's rating field names")
    args = parser.parse_args()
    fields, projects = read_projects()
    if args.proposal is None:
        replay(fields, projects)
        return
    if not isinstance(args.proposal, dict):
        parser.error("--proposal expects a JSON object")
    try:
        profile = tuple(parse_value(name, args.proposal.get(name)) for name in fields)
    except ValueError as error:
        parser.error(str(error))
    model = BudgetModel(fields, projects[:WARMUP])
    model.learn(projects[WARMUP:])
    show_decision(model, "New proposal", profile)


if __name__ == "__main__":
    main()
