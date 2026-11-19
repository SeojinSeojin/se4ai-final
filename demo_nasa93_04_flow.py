"""Replay NASA software proposals with estimates made before outcomes are revealed."""

from pathlib import Path
from statistics import median

import ezr


SEED_PROJECTS = 10
NEIGHBORS = 5
CHECK_EVERY = 5
STABLE_CHECKS = 2
TOLERANCE = 0.10


def estimate(history, proposal, exclude=None):
    """Use the median known outcome among the five closest past projects."""
    if all(proposal[col.at] == "?" for col in history.x):
        return ["?"] * len(proposal)

    neighbors = sorted(
        (row for row in history.rows if row is not exclude),
        key=lambda row: ezr.xdist(history, proposal, row),
    )[:NEIGHBORS]
    forecast = ["?"] * len(proposal)
    for col in history.y:
        values = [row[col.at] for row in neighbors if row[col.at] != "?"]
        if values:
            forecast[col.at] = median(values)
    return forecast


def decision(benchmark, forecast, approve_cutoff, reject_cutoff):
    if any(forecast[col.at] == "?" for col in benchmark.y):
        return "QUESTION (insufficient information)"
    score = ezr.ydist(benchmark, forecast)
    if score < approve_cutoff:
        return "APPROVE"
    if score > reject_cutoff:
        return "REJECT"
    return "QUESTION"


def panel_estimates(history, panel):
    forecasts = [
        estimate(history, profile, exclude=original) for profile, original in panel
    ]
    return [forecast[col.at] for forecast in forecasts for col in history.y]


def within_tolerance(reference, current):
    return all(
        old != "?" and new != "?" and abs(new - old) <= TOLERANCE * max(1, abs(old))
        for old, new in zip(reference, current)
    )


def display(value):
    return "unavailable" if value == "?" else f"{value:,.1f}"


def main():
    data = ezr.csv(str(Path(__file__).resolve().parent / "data" / "nasa93dem.csv"))
    header = next(data)
    seed = [next(data) for _ in range(SEED_PROJECTS)]
    history = ezr.Tbl([header, *seed])
    benchmark = ezr.clone(history, seed)
    scores = sorted(
        ezr.ydist(benchmark, row)
        for row in seed
        if all(row[col.at] != "?" for col in benchmark.y)
    )
    if len(scores) >= 3:
        approve_cutoff = scores[len(scores) // 3]
        reject_cutoff = scores[2 * len(scores) // 3]
    else:
        approve_cutoff, reject_cutoff = float("-inf"), float("inf")

    def profile(row):
        inputs = ["?"] * len(header)
        for col in history.x:
            inputs[col.at] = row[col.at]
        return inputs

    # Check the same profiles throughout, leaving each one's own outcome out.
    panel = [(profile(row), row) for row in seed[::2]]
    reference = panel_estimates(history, panel)
    reference_count = SEED_PROJECTS
    stable_checks = 0
    confirmed_at = None
    checkpoints = []
    goals = {col.txt: col.at for col in history.y}
    print("NASA software proposal review")
    print("The first 10 records establish the benchmark. The rest arrive in file order.")
    print("Estimates use the middle outcome from the five most similar past projects.")
    print("Approve above the benchmark's top-third boundary, reject below its bottom-third")
    print("boundary, and question the rest. The rating favors more code delivered,")
    print("fewer staff-months and fewer defects, with equal weight after standardization.")
    print()

    def check_stability(count):
        nonlocal reference, reference_count, stable_checks, confirmed_at
        current = panel_estimates(history, panel)
        if within_tolerance(reference, current):
            stable_checks += 1
            if stable_checks == STABLE_CHECKS:
                confirmed_at = count
                checkpoints.append(f"{count} projects — stability confirmed")
        else:
            if confirmed_at is not None:
                checkpoints.append(f"{count} projects — estimates moved outside tolerance")
            reference, reference_count = current, count
            stable_checks, confirmed_at = 0, None

    for row in data:
        past = len(history.rows)
        forecast = estimate(history, profile(row))
        action = decision(benchmark, forecast, approve_cutoff, reject_cutoff)
        print(
            f"Project {row[0]:>2} | {action:<8} | {past} past projects | "
            f"{display(forecast[goals['Effort-']])} staff-months, "
            f"{display(forecast[goals['Defects-']])} defects, "
            f"{display(forecast[goals['Kloc+']])} thousand lines of code"
        )
        # The archive reveals the outcome only after the proposal is scored.
        ezr.addRow(history, row)
        if len(history.rows) % CHECK_EVERY == 0:
            check_stability(len(history.rows))

    total = len(history.rows)
    print("\nWhen did the estimates settle?")
    print("Every five completed projects, we re-estimate five fixed proposal profiles.")
    print("All three estimates for all five profiles must stay within 10% of the")
    print("same starting estimates for two consecutive checks. Any later breach")
    print("resets the stability check.")
    for event in checkpoints:
        print(event)
    if total % CHECK_EVERY:
        # The short final batch can disprove stability but cannot confirm it.
        if not within_tolerance(reference, panel_estimates(history, panel)):
            if confirmed_at is not None:
                print(f"{total} projects — estimates moved outside tolerance")
            confirmed_at = None

    if confirmed_at is None:
        print(f"By the end of the replay at {total} projects, stability had not "
              "been re-established." if checkpoints else
              f"No stability threshold was reached after {total} projects.")
    else:
        print(f"The estimates settled at {reference_count} past projects, were confirmed "
              f"at {confirmed_at}, and held through {total}.")


if __name__ == "__main__":
    main()
