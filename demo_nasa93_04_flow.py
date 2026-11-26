"""Replay NASA software proposals and screen a new proposal on demand."""

import argparse
import csv
from math import isfinite
from pathlib import Path
from random import Random
from statistics import quantiles


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
LIMITS = {"Kloc+": 10, "Effort-": 250, "Defects-": 1500}
LABELS = {"Kloc+": "thousand lines", "Effort-": "staff-months",
          "Defects-": "expected defects"}
NEIGHBORS = 9
PANEL_SIZE = 12
CHECK_EVERY = 10
TOLERANCE = 0.10
CHECKS_TO_SETTLE = 3


def parse_cell(name, value):
    value = value.strip()
    if value in {"?", ""}:
        return None
    if name[0].isupper():
        number = float(value)
        if not isfinite(number):
            raise ValueError(f"{name} must be finite")
        return number
    return value


def load_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        fields = [name for name in reader.fieldnames if not name.endswith("X")]
        goals = [name for name in fields if name.endswith(("+", "-"))]
        features = [name for name in fields if name not in goals]
        projects = [
            (row["idX"], {name: parse_cell(name, row[name]) for name in features},
             {name: parse_cell(name, row[name]) for name in goals})
            for row in reader
        ]
    return features, projects


class Screening:
    def __init__(self, features, limits):
        self.features = features
        self.limits = limits
        self.history = []
        self.ranges = {}

    def learn(self, profile, outcomes):
        self.history.append((profile, outcomes))
        for name in self.features:
            value = profile.get(name)
            if name[0].isupper() and value is not None:
                low, high = self.ranges.get(name, (value, value))
                self.ranges[name] = min(low, value), max(high, value)

    def distance(self, proposal, past):
        differences = []
        for name in self.features:
            left, right = proposal.get(name), past.get(name)
            if left is None or right is None:
                continue
            if name in self.ranges:
                low, high = self.ranges[name]
                delta = min(1, abs(left - right) / (high - low)) if high > low else left != right
            else:
                delta = left != right
            differences.append(delta)
        if len(differences) * 2 < len(self.features):
            return float("inf")
        # Prefer fuller comparisons when observed differences are otherwise similar.
        return (sum(differences) + 0.5 * (len(self.features) - len(differences))) / len(self.features)

    def screen(self, profile):
        candidates = [(self.distance(profile, past), outcomes)
                      for past, outcomes in self.history]
        candidates = sorted((item for item in candidates if item[0] <= 0.35),
                            key=lambda item: item[0])
        estimates = {}
        for name in self.limits:
            values = [outcomes[name] for _, outcomes in candidates
                      if outcomes[name] is not None][:NEIGHBORS]
            if len(values) == NEIGHBORS:
                estimates[name] = quantiles(values, n=4, method="inclusive")
        if len(estimates) != len(self.limits):
            return "Question", estimates, "too few comparable projects with recorded outcomes"
        clear = []
        breach = []
        for name, (low, _, high) in estimates.items():
            limit = self.limits[name]
            clear.append(low >= limit if name.endswith("+") else high <= limit)
            if (high < limit if name.endswith("+") else low > limit):
                breach.append(LABELS[name])
        if breach:
            return "Reject", estimates, "historical range misses the limit for " + ", ".join(breach)
        if all(clear):
            return "Approve", estimates, "historical ranges clear all three limits"
        return "Question", estimates, "a historical range crosses a limit"


def show(label, result):
    decision, estimates, reason = result
    detail = ", ".join(f"{middle:,.1f} {LABELS[name]} ({low:,.1f}–{high:,.1f})"
                       for name, (low, middle, high) in estimates.items())
    print(f"{label} — {decision}. {reason.capitalize()}." + (f" {detail}." if detail else ""))


def check_change(previous, current, limits):
    complete = 0
    largest = 0.0
    changed = 0
    for (old_decision, old, _), (new_decision, new, _) in zip(previous, current):
        changed += old_decision != new_decision
        if old.keys() == new.keys() == limits.keys():
            complete += 1
            for name in limits:
                for before, after in zip(old[name], new[name]):
                    largest = max(largest, abs(after - before) / max(abs(before), 1))
    return complete, largest, changed


def replay(policy, projects):
    # Shuffle the retrospective simulation so adjacent projects from one center
    # do not dominate the early history. Panel outcomes are never used.
    Random(93).shuffle(projects)
    panel = [profile for _, profile, _ in projects[:PANEL_SIZE]]
    stream = projects[PANEL_SIZE:]
    previous = [policy.screen(profile) for profile in panel]
    checks = []
    for seen, (project_id, profile, outcomes) in enumerate(stream, start=1):
        show(f"Arrival {seen:2d} (project {project_id}, {seen - 1} past projects)", policy.screen(profile))
        policy.learn(profile, outcomes)
        if seen % CHECK_EVERY == 0 or seen == len(stream):
            current = [policy.screen(profile) for profile in panel]
            checks.append((seen, *check_change(previous, current, policy.limits)))
            previous = current

    print("\nWhen do the estimates settle?")
    print(f"I check the same {len(panel)} reserved profiles every {CHECK_EVERY} completed projects.")
    print(f"Settled means {CHECKS_TO_SETTLE} full checks in a row with estimates for every profile,")
    print(f"no decision changes, and every estimate and range endpoint moving at most {TOLERANCE:.0%}.")
    streak = 0
    first_settled = None
    settled_at = None
    for seen, complete, largest, changed in checks:
        movement = f"largest movement {largest:.0%}" if complete else "movement unavailable"
        print(f"  After {seen:2d} projects — {complete}/{len(panel)} profiles comparable across both checks, "
              f"{movement}, {changed} decision changes.")
        if complete != len(panel) or largest > TOLERANCE or changed:
            streak = 0
            settled_at = None
        elif seen % CHECK_EVERY == 0:
            streak += 1
            if streak == CHECKS_TO_SETTLE:
                settled_at = seen
                if first_settled is None:
                    first_settled = seen
    if settled_at is not None:
        print(f"The final stretch met the rule starting at {settled_at} completed projects.")
    elif first_settled is None:
        print(f"No settling point was found after {len(stream)} completed projects under this rule.")
    else:
        print(f"The estimates first settled at {first_settled} projects and later moved outside the rule.")


def main():
    features, projects = load_projects()
    parser = argparse.ArgumentParser(description="Screen NASA software proposals against planning limits.")
    parser.add_argument("--proposal", nargs="*", metavar="FIELD=VALUE",
                        help="score a new proposal using these ratings: " + ", ".join(features))
    flags = {"Kloc+": "--min-kloc", "Effort-": "--max-effort", "Defects-": "--max-defects"}
    for name, flag in flags.items():
        parser.add_argument(flag, type=float, default=LIMITS[name], help=f"limit in {LABELS[name]}")
    args = parser.parse_args()
    limits = {name: getattr(args, flag[2:].replace("-", "_")) for name, flag in flags.items()}
    if any(not isfinite(value) or value < 0 for value in limits.values()):
        parser.error("planning limits must be finite and nonnegative")
    proposal = {}
    if args.proposal is not None:
        for item in args.proposal:
            name, sep, value = item.partition("=")
            if not sep or name not in features or name in proposal:
                parser.error(f"expected a unique proposal rating as FIELD=VALUE, got {item!r}")
            try:
                proposal[name] = parse_cell(name, value)
            except ValueError as error:
                parser.error(str(error))

    policy = Screening(features, limits)
    print("Software proposal decisions for Morgan")
    print(f"Planning limits — at least {limits['Kloc+']:g} thousand lines delivered, "
          f"at most {limits['Effort-']:g} staff-months and {limits['Defects-']:g} expected defects.")
    print("The default limits are illustrative. Set your own with the command-line options.")
    print(f"Estimates show the median and middle half of {NEIGHBORS} comparable past projects per measure.")
    print("The defect figures in this dataset are expert estimates of defects.")
    if args.proposal is None:
        print("In this shuffled replay, each decision comes before its project's outcomes are added.")
        print("The replay treats each project as completed before the next proposal arrives.\n")
        replay(policy, projects)
        print("\nTo screen an incoming proposal, use --proposal FIELD=VALUE ... (see --help for fields).")
    else:
        for _, profile, outcomes in projects:
            policy.learn(profile, outcomes)
        show("Incoming proposal", policy.screen(proposal))


if __name__ == "__main__":
    main()
