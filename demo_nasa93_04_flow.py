"""Replay NASA software proposals and check whether forecasts settle."""

import csv
from math import log
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
OUTCOMES = ("Effort-", "Defects-")
WARM_UP = 20
PANEL_SIZE = 10
NEIGHBORS = 7
CHECK_EVERY = 10
TOLERANCE = 0.10
CHECKS_TO_SETTLE = 3


def load_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        features = [name for name in reader.fieldnames if not name.endswith(
            ("X", "+", "-")
        )]
        projects = []
        for raw in reader:
            project = {"idX": raw["idX"].strip(), "YearX": int(raw["YearX"])}
            for name in (*features, SIZE, *OUTCOMES):
                value = raw[name].strip()
                if value not in ("?", ""):
                    project[name] = float(value) if name[0].isupper() else value
            projects.append(project)
    return features, sorted(projects, key=lambda project: project["YearX"])


def usable(project):
    return project.get(SIZE, 0) > 0 and all(name in project for name in OUTCOMES)


def forecast(proposal, history, features):
    size = proposal.get(SIZE, 0)
    if size <= 0 or len(history) < NEIGHBORS:
        return None

    def distance(project):
        shared = [name for name in features if name in proposal and name in project]
        mismatch = sum(proposal[name] != project[name] for name in shared)
        # With no shared ratings, rank by size alone.
        return abs(log(size / project[SIZE])) + (mismatch / len(shared) if shared else 0)

    peers = sorted(history, key=distance)[:NEIGHBORS]
    return tuple(size * median(peer[name] / peer[SIZE] for peer in peers)
                 for name in OUTCOMES)


def decision(estimates, size, benchmarks):
    if estimates is None:
        return "Question"
    comparisons = [estimate / size for estimate in estimates]
    if all(rate <= benchmark for rate, benchmark in zip(comparisons, benchmarks)):
        return "Approve"
    if any(rate > 2 * benchmark for rate, benchmark in zip(comparisons, benchmarks)):
        return "Reject"
    return "Question"


def within_tolerance(before, after):
    return all(abs(new - old) <= TOLERANCE * max(abs(old), 1)
               for old, new in zip(before, after))


def main():
    features, projects = load_projects()
    history = [project for project in projects[:WARM_UP] if usable(project)]
    panel = [project for project in projects[-PANEL_SIZE:] if project.get(SIZE, 0) > 0]
    arrivals = projects[WARM_UP:-PANEL_SIZE]
    benchmarks = tuple(median(project[name] / project[SIZE] for project in history)
                       for name in OUTCOMES)

    print("1. Should Morgan approve, question, or reject each proposal?")
    print("   Historical replay in recorded year order, with ties kept in file order.")
    print("   We start with the first 20 records and treat recorded size as planned size.")
    print("   Forecasts use the median effort and defect rates of seven past projects")
    print("   with similar size and ratings. Each outcome becomes available only after")
    print("   its decision in the replay. Live updates would wait for completed projects.")
    print(f"   Starting benchmarks per thousand lines are {benchmarks[0]:.1f} staff-months"
          f" and {benchmarks[1]:.1f} defects.")
    print("   Approve if both forecast rates are at or below benchmark. Reject if either")
    print("   exceeds twice its benchmark. Question the rest, including missing forecasts.")
    print()

    def panel_forecasts():
        return [forecast(project, history, features) for project in panel]

    anchor = panel_forecasts()
    anchor_count = len(history)
    streak = 0
    settled_at = None
    reviews = []
    for index, proposal in enumerate(arrivals, 1):
        estimates = forecast(proposal, history, features)
        advice = decision(estimates, proposal.get(SIZE, 0), benchmarks)
        detail = (f"{estimates[0]:,.1f} staff-months, {estimates[1]:,.0f} defects"
                  if estimates is not None else "insufficient information for a forecast")
        print(f"   Project {proposal['idX']:>2} ({proposal['YearX']})  {advice:<8}  {detail}")
        if usable(proposal):
            history.append(proposal)
        full_check = index % CHECK_EVERY == 0
        if full_check or index == len(arrivals):
            current = panel_forecasts()
            steady = sum(within_tolerance(before, after)
                         for before, after in zip(anchor, current))
            reviews.append((len(history), anchor_count, steady))
            if steady < len(panel):
                anchor, anchor_count = current, len(history)
                streak, settled_at = 0, None
            elif full_check:
                streak += 1
                if streak == CHECKS_TO_SETTLE:
                    settled_at = len(history)

    print()
    print("2. How many completed projects does it take for estimates to settle?")
    print(f"   We reserve the last {PANEL_SIZE} records as a fixed set of proposal profiles.")
    print(f"   Every {CHECK_EVERY} arrivals, we check whether both forecasts for every")
    print(f"   profile stay within {TOLERANCE:.0%} of the same baseline"
          " (with a one-unit minimum")
    print("   baseline for the percentage). Three full checks in a row count as settled.")
    print("   A failed check starts a new baseline. The final partial check can break a")
    print("   streak. Counts below include the starting history.")
    for count, baseline, steady in reviews:
        print(f"   {count:>2} completed projects vs. baseline at {baseline:>2}  "
              f"{steady:>2} of {len(panel)} profiles within tolerance")
    if settled_at is None:
        print(f"   We have yet to see sustained stability after {len(history)} completed projects.")
    else:
        print(f"   Estimates settled at {settled_at} completed projects and held through "
              f"the final check at {len(history)}.")
    print("   This measures how much forecasts change as history grows.")


if __name__ == "__main__":
    main()
