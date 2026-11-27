"""Replay NASA93 proposals and measure how much the estimates change."""

from statistics import median

from demo_marketing_02_guess import make_neighbor_finder
from demo_nasa93_02_guess import (
    DATA, DEFECTS, EFFORT, HIGH_COMPLEXITY, OTHER_COMPLEXITY, SIZE, read_moot,
)

TARGETS = (EFFORT, DEFECTS)
FEATURES = (SIZE, "higher_complexity")
STARTING_HISTORY = 30
REFERENCE_COUNT = 10
CHECK_EVERY = 5
MAX_CHANGE = 0.10
STABLE_CHECKS = 3


def make_estimator(history):
    finders = [make_neighbor_finder(history, FEATURES, target) for target in TARGETS]

    def estimate(proposal):
        matches = [[value for _, _, value in find(proposal)] for find in finders]
        if all(matches):
            return tuple(median(values) for values in matches)

    return estimate


def decision(estimates, size, baseline):
    if estimates is None or size is None or size <= 0:
        return "Question"
    ratios = [value / (size * rate) for value, rate in zip(estimates, baseline)]
    if max(ratios) > 1.2:
        return "Reject"
    if max(ratios) <= 0.8:
        return "Approve"
    return "Question"


def main():
    projects = []
    for record, row in enumerate(read_moot(DATA), start=1):
        complexity = row["cplx"]
        higher = None
        if complexity in HIGH_COMPLEXITY | OTHER_COMPLEXITY:
            higher = int(complexity in HIGH_COMPLEXITY)
        projects.append(dict(row, record=record, higher_complexity=higher))

    # Spread the fixed reference profiles across the file and keep them out of training.
    step = max(1, len(projects) // REFERENCE_COUNT)
    reference = projects[::step][:REFERENCE_COUNT]
    reference_ids = {row["record"] for row in reference}
    stream = [row for row in projects if row["record"] not in reference_ids]
    history, proposals = stream[:STARTING_HISTORY], stream[STARTING_HISTORY:]
    baseline = [
        median(row[target] / row[SIZE] for row in history if row[SIZE] and row[target] is not None)
        for target in TARGETS
    ]
    estimate = make_estimator(history)
    previous = [estimate(row) for row in reference]
    checks = []
    learned = 0

    print("What should Morgan do with each incoming proposal?")
    print(f"Replay in file order, starting with {len(history)} completed projects. "
          "Each proposal is scored before its outcomes enter the history.")
    print("Estimates use planned size and rated complexity. Defect figures in NASA93dem "
          "are expert estimates.")
    print(f"Trial benchmarks from the starting history are {baseline[0]:.2f} staff-months "
          f"and {baseline[1]:.2f} defects per thousand lines of code.")
    print("KLOC means thousands of lines of code. Record numbers count data rows.")
    print("Approve when both estimates are at most 80% of their size-based benchmarks. "
          "Reject when either exceeds 120%. Question the rest.")

    for index, row in enumerate(proposals, start=1):
        estimates = estimate(row)
        action = decision(estimates, row[SIZE], baseline)
        outlook = (f"{estimates[0]:,.1f} staff-months, {estimates[1]:,.0f} defects"
                   if estimates is not None else "estimates unavailable")
        size = f"{row[SIZE]:g} KLOC" if row[SIZE] is not None else "size unknown"
        print(f"Record {row['record']:>2} | {action:8} | {size} | {outlook}")

        if all(row[target] is None for target in TARGETS):
            continue
        history.append(row)
        estimate = make_estimator(history)
        learned += 1
        if learned % CHECK_EVERY == 0 or index == len(proposals):
            current = [estimate(profile) for profile in reference]
            changes = [
                abs(after - before) / max(abs(before), 1)
                for old, new in zip(previous, current) if old is not None and new is not None
                for before, after in zip(old, new)
            ]
            change = max(changes) if len(changes) == len(reference) * len(TARGETS) else None
            checks.append((len(history), change))
            previous = current

    print("\nWhen do the effort and defect estimates settle?")
    print(f"After every {CHECK_EVERY} new completed projects and at the end, compare both estimates on the same "
          f"{len(reference)} reserved profiles. Each estimate must change by at most "
          f"{MAX_CHANGE:.0%} for {STABLE_CHECKS} checks in a row, using a minimum "
          "denominator of one unit for percentage changes.")
    streak = 0
    settled_at = None
    for seen, change in checks:
        display = f"{change:.1%}" if change is not None else "unavailable"
        print(f"After {seen:>2} completed projects | Largest change {display}")
        streak = streak + 1 if change is not None and change <= MAX_CHANGE else 0
        if streak == STABLE_CHECKS:
            settled_at = seen
        elif streak == 0:
            settled_at = None

    if settled_at is None:
        print(f"After {len(history)} completed projects, we still need more evidence "
              "to call the estimates steady.")
    else:
        print(f"The estimates met the stability rule after {settled_at} completed projects "
              "and stayed within the limit through the last check.")


if __name__ == "__main__":
    main()
