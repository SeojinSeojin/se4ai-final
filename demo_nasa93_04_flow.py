"""Replay the NASA project archive as sequential proposal reviews."""

import csv
from pathlib import Path
from statistics import median, quantiles


WARMUP = 12
NEIGHBORS = 7
CHECK_EVERY = 5
TOLERANCE = 0.10
STABLE_INTERVALS = 3


def read_projects(path):
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.reader(source)
        names = [name.strip() for name in next(reader)]
        rows = []
        for record in reader:
            if not record:
                continue
            row = {}
            for name, value in zip(names, record, strict=True):
                value = value.strip()
                row[name] = (
                    None if value == "?" else
                    float(value) if name[0].isupper() else
                    value
                )
            rows.append(row)
    return names, rows


def estimate(proposal, history, features, goals):
    ranges = {}
    for name in features:
        if name[0].isupper():
            values = [row[name] for row in history if row[name] is not None]
            if values:
                ranges[name] = max(values) - min(values)

    distances = []
    for index, row in enumerate(history):
        differences = []
        for name in features:
            left, right = proposal[name], row[name]
            if left is None or right is None:
                continue
            if name in ranges and ranges[name]:
                differences.append(min(1, abs(left - right) / ranges[name]))
            else:
                differences.append(float(left != right))
        # Unavailable comparisons supply no evidence of similarity.
        if differences:
            distance = (sum(differences) + len(features) - len(differences)) / len(features)
            distances.append((distance, index))
    distances.sort()

    # Include everyone tied at the cutoff so archive order cannot break a tie.
    predictions = []
    for goal in goals:
        observed = [(distance, history[index][goal]) for distance, index in distances
                    if history[index][goal] is not None]
        if len(observed) < NEIGHBORS:
            return None
        cutoff = observed[NEIGHBORS - 1][0]
        predictions.append(median(value for distance, value in observed if distance <= cutoff))
    return predictions


def decision(predictions, history, goals):
    size, effort, defects = predictions
    if size <= 0:
        return "QUESTION", "a positive size estimate is needed to compare costs"
    bands = []
    for goal, predicted_rate in zip(goals[1:], (effort / size, defects / size)):
        rates = [row[goal] / row[goals[0]] for row in history
                 if row[goals[0]] is not None and row[goals[0]] > 0
                 and row[goal] is not None]
        if len(rates) < NEIGHBORS:
            return "QUESTION", "too few completed projects have comparable rates"
        lower, upper = quantiles(rates, n=3, method="inclusive")
        if predicted_rate < lower:
            bands.append("low")
        elif predicted_rate > upper:
            bands.append("high")
        else:
            bands.append("middle")
    if bands == ["low", "low"]:
        return "APPROVE", "staff-months and defects per KLOC are both low"
    if bands == ["high", "high"]:
        return "REJECT", "staff-months and defects per KLOC are both high"
    return "QUESTION", f"staff-months per KLOC are {bands[0]} and defects per KLOC are {bands[1]}"


def check_stability(checkpoints):
    """Find the start of a stable window that holds through the final check."""
    for start in range(len(checkpoints) - STABLE_INTERVALS):
        window = checkpoints[start:]
        if any(snapshot is None for _, snapshot in window):
            continue
        baseline = window[0][1]
        if all(
            abs(value - original) <= TOLERANCE * max(abs(original), 1)
            for _, snapshot in window[1:]
            for value, original in zip(snapshot, baseline)
        ):
            return window[0][0], window[STABLE_INTERVALS][0]
    return None


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    names, projects = read_projects(path)
    features = [name for name in names if not name.endswith(("X", "+", "-"))]
    goals = ["Kloc+", "Effort-", "Defects-"]
    history = []
    checkpoints = []
    # Keep these rating profiles fixed so changes reflect added history.
    probes = [{name: row[name] for name in features} for row in projects[:WARMUP]]

    print("NASA software proposal reviews")
    print("Each row is reviewed in file order before its outcomes are added to the archive.")
    print("Estimates use completed projects with the most similar proposal ratings.")
    print(f"The first {WARMUP} completed projects build the initial archive.")
    print("Decisions compare staff-months and defects per thousand lines of code (KLOC).")
    print("Both rates in the lowest historical third earn approval. Both in the highest earn rejection.")
    print()
    for arrival, project in enumerate(projects, 1):
        predictions = estimate(project, history, features, goals) if len(history) >= WARMUP else None
        if predictions is None:
            print(f"Proposal {arrival:02d}  QUESTION — too few comparable completed projects")
        else:
            action, reason = decision(predictions, history, goals)
            size, effort, defects = predictions
            print(f"Proposal {arrival:02d}  {action} — {reason}. "
                  f"Estimated {size:,.1f} KLOC, {effort:,.1f} staff-months, {defects:,.1f} defects.")
        history.append(project)
        if arrival >= WARMUP and (
            (arrival - WARMUP) % CHECK_EVERY == 0 or arrival == len(projects)
        ):
            forecasts = [estimate(probe, history, features, goals) for probe in probes]
            snapshot = None if any(forecast is None for forecast in forecasts) else [
                value for forecast in forecasts for value in forecast
            ]
            checkpoints.append((arrival, snapshot))

    print("\nWhen did the estimates settle?")
    print("Every five completions and at the end, I re-estimate the same 12 rating profiles.")
    print("I look for every estimate to stay within 10% of its starting value "
          "(with a minimum tolerance of 0.1 in its own units) for three later checks "
          "and through the end of the archive.")
    stable = check_stability(checkpoints)
    if stable:
        start, confirmed = stable
        print(f"Estimates settled at {start} completed projects, met the three-check rule "
              f"by {confirmed}, and stayed within tolerance through {len(history)}.")
    else:
        print(f"After {len(history)} completed projects, the estimates have yet to settle by this rule.")


if __name__ == "__main__":
    main()
