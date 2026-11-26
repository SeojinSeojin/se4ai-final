"""Replay NASA93 proposals using only outcomes revealed after earlier decisions."""

import csv
from pathlib import Path
from statistics import median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = GOALS = ("Kloc+", "Effort-", "Defects-")
NEIGHBORS = 7
CHECK_EVERY = 5
FIRST_CHECK = 13
TOLERANCE = 0.10
REQUIRED_CHECKS = 3


def read_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        inputs = tuple(name for name in reader.fieldnames
                       if not name.endswith(("+", "-", "X")))
        projects = []
        for index, raw in enumerate(reader, 1):
            row = {}
            for name, value in raw.items():
                if name.endswith("X"):
                    continue
                value = value.strip()
                row[name] = (None if value in ("?", "") else
                             float(value) if name[0].isupper() else value)
            projects.append((index, row))
    return inputs, projects


def estimate(proposal, history, inputs):
    # Scale numeric inputs using prior projects only. Each known rating
    # gets an equal vote, and incomplete comparisons require half the inputs.
    spans = {}
    for name in inputs:
        if name[0].isupper():
            values = [row[name] for row in history if row[name] is not None]
            spans[name] = max(values) - min(values) if values else 0

    peers = []
    for row in history:
        differences = []
        for name in inputs:
            left, right = proposal[name], row[name]
            if left is None or right is None:
                continue
            span = spans.get(name, 0)
            differences.append(min(1, abs(left - right) / span) if span
                               else float(left != right))
        if differences and 2 * len(differences) >= len(inputs):
            peers.append((sum(differences) / len(differences), row))

    if len(peers) < NEIGHBORS:
        return None
    cutoff = sorted(distance for distance, _ in peers)[NEIGHBORS - 1]
    nearest = [(distance, row) for distance, row in peers if distance <= cutoff]
    return tuple(median(row[name] for _, row in nearest) for name in GOALS)


def decision(forecast, history):
    if forecast is None:
        return "QUESTION", "too few comparable completed projects"

    size, effort, defects = forecast
    rates = effort / size, defects / size
    past_rates = (
        [row[EFFORT] / row[SIZE] for row in history],
        [row[DEFECTS] / row[SIZE] for row in history],
    )
    bands = [quantiles(values, n=4, method="inclusive") for values in past_rates]
    if all(rate > band[2] for rate, band in zip(rates, bands)):
        return "REJECT", "both staff time and defects per unit of code are high"
    if all(rate <= band[1] for rate, band in zip(rates, bands)):
        return "APPROVE", "both staff time and defects per unit of code are at or below typical"
    return "QUESTION", "staff time or defects per unit of code exceed the historical median"


def report_stability(checkpoints):
    print("\nWhen do the estimates settle?")
    print("Every five completions, re-estimate five fixed profiles spaced across the file.")
    print("Each profile’s own outcome is left out of its stability estimate.")
    print("Settled means all three estimates move by at most 10% at three consecutive checks.")
    streak = 0
    settled_at = None
    for (before_count, before), (count, current) in zip(checkpoints, checkpoints[1:]):
        if any(values is None for values in before + current):
            streak = 0
            settled_at = None
            print(f"  {before_count:2} to {count:2} completed | too few comparable projects")
            continue
        largest = max(abs(new - old) / max(abs(old), 1)
                      for previous, updated in zip(before, current)
                      for old, new in zip(previous, updated))
        streak = streak + 1 if largest <= TOLERANCE else 0
        if streak == 0:
            settled_at = None
        elif streak == REQUIRED_CHECKS:
            settled_at = count
        print(f"  {before_count:2} to {count:2} completed | largest change {largest:6.1%}")
    if settled_at is None:
        print("The estimates had not settled by the final check under this rule.")
    else:
        print(f"The estimates settled at {settled_at} completed projects and "
              f"held through the final check at {checkpoints[-1][0]}.")
    print("This measures consistency on five profiles. Forecast accuracy requires a separate check.")


def main():
    inputs, projects = read_projects()
    probes = [projects[i * (len(projects) - 1) // 4][1] for i in range(5)]
    history = []
    checkpoints = []
    print("NASA93 proposal desk")
    print("Proposals arrive in file order. Each actual outcome is revealed after its decision.")
    print("Forecasts use median outcomes from the seven closest prior projects, including ties.")
    print("More delivered code is favorable at equal staff time and defects.")
    print("Approve when both rates are at or below their historical medians.")
    print("Reject when both exceed their historical upper quartiles. Question the rest.\n")

    for number, proposal in projects:
        forecast = estimate(proposal, history, inputs)
        action, reason = decision(forecast, history)
        details = ""
        if forecast is not None:
            size, effort, defects = forecast
            details = f" | {effort:,.1f} staff-months, {defects:,.0f} defects, {size:,.1f} thousand lines"
        print(f"Proposal {number:02d} | {action:8} | {reason}{details}", flush=True)

        if all(proposal[name] is not None for name in GOALS) and proposal[SIZE] > 0:
            history.append(proposal)
            count = len(history)
            if count >= FIRST_CHECK and (count - FIRST_CHECK) % CHECK_EVERY == 0:
                forecasts = [estimate(probe, [row for row in history if row is not probe], inputs)
                             for probe in probes]
                checkpoints.append((count, forecasts))

    report_stability(checkpoints)


if __name__ == "__main__":
    main()
