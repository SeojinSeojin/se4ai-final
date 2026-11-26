"""Compare effort forecasts and staffing rules on historical NASA93 projects."""

import csv
from collections import defaultdict
from math import exp, log, log1p, sqrt
from pathlib import Path
from statistics import mean, median

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
PEOPLE = ("acap", "pcap")
RATING = {label: i for i, label in enumerate(("vl", "l", "n", "h", "vh", "xh"))}
RIDGE = 2.0


def load_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        names = [name for name in reader.fieldnames if not name.endswith("X")]
        factors = [name for name in names if not name.endswith(("+", "-"))]
        rows = []
        for record in reader:
            row = {}
            for name in names:
                value = record[name].strip()
                row[name] = (
                    None if value in ("", "?") else
                    float(value) if name[0].isupper() else value
                )
            if row[SIZE] is not None and row[SIZE] > 0:
                rows.append(row)
    return rows, factors


def fit(training, factors, outcome):
    """Fit a log-size power curve, optionally adjusted by ridge-penalized ratings."""
    rows = [row for row in training if row[outcome] is not None]
    encode = [lambda row: log(row[SIZE])]
    for name in factors:
        known = [row[name] for row in rows if row[name] is not None]
        if not known:
            continue
        if name[0].isupper():
            middle = median(known)
            encode.append(lambda row, n=name, m=middle: m if row[n] is None else row[n])
        else:
            for value in sorted(set(known)):
                encode.append(lambda row, n=name, v=value: float(row[n] == v))

    columns = []
    for feature in encode:
        values = [feature(row) for row in rows]
        center = mean(values)
        scale = sqrt(mean((value - center) ** 2 for value in values))
        if scale:
            columns.append((feature, center, scale, [(v - center) / scale for v in values]))

    logged = [log1p(row[outcome]) for row in rows]
    intercept = mean(logged)
    residuals = [value - intercept for value in logged]
    weights = [0.0] * len(columns)
    for _ in range(400):
        largest = 0.0
        for i, (_, _, _, values) in enumerate(columns):
            penalty = 0.0 if columns[i][0] is encode[0] else RIDGE
            step = (sum(x * error for x, error in zip(values, residuals))
                    - penalty * weights[i]) / (len(rows) + penalty)
            weights[i] += step
            residuals = [error - step * x for x, error in zip(values, residuals)]
            largest = max(largest, abs(step))
        if largest < 1e-8:
            break

    def predict(row):
        score = intercept + sum(
            weight * (feature(row) - center) / scale
            for weight, (feature, center, scale, _) in zip(weights, columns)
        )
        return max(0.0, exp(score) - 1.0)

    return predict


def capability(row):
    return tuple(RATING[row[name]] for name in PEOPLE)


def staffing_trial(held_out, training, factors, effort_model, top):
    """Replay a choice among recorded teams for a single matched context."""
    eligible = [
        row for row in held_out
        if all(row[name] in RATING for name in PEOPLE)
        and row[EFFORT] is not None and row[DEFECTS] is not None
    ]
    anchors = [
        row for row in eligible
        if any(capability(peer) != capability(row)
               and row[SIZE] / 2 <= peer[SIZE] <= row[SIZE] * 2 for peer in eligible)
    ]
    if not anchors:
        return None

    typical_size = median(row[SIZE] for row in eligible)
    strongest = max(anchors, key=lambda row: (
        capability(row) == top, sum(capability(row)), min(capability(row)),
        -abs(log(row[SIZE] / typical_size)),
    ))
    size = strongest[SIZE]
    peers = sorted(eligible, key=lambda row: abs(log(row[SIZE] / size)))
    options = {}
    for row in peers:
        if size / 2 <= row[SIZE] <= size * 2:
            options.setdefault(capability(row), row)
    options[capability(strongest)] = strongest
    defect_model = fit(training, factors, DEFECTS)

    def predicted_cost(row):
        proposal = dict(row, **{SIZE: size})
        # Give equal weight to proportional differences in effort and defects.
        return log1p(effort_model(proposal)) + log1p(defect_model(proposal))

    advice = min([strongest, *options.values()], key=predicted_cost)
    return (
        capability(strongest) == top, capability(advice) != capability(strongest),
        tuple(advice[name] / advice[SIZE] * size for name in (EFFORT, DEFECTS)),
        (strongest[EFFORT], strongest[DEFECTS]),
    )


def effort_answer(errors):
    baseline, model = (mean(values) for values in errors)
    print("\n1. Does the effort estimate beat code size alone?")
    print(f"Average miss across {len(errors[0])} held-out projects")
    print(f"  Code size alone       {baseline:7.1f} staff-months")
    print(f"  Size and ratings      {model:7.1f} staff-months")
    print(f"Median miss was {median(errors[0]):.1f} staff-months for size alone "
          f"and {median(errors[1]):.1f} for size and ratings.")
    if model < baseline:
        print(f"Yes. Size and ratings reduced the average miss by {1 - model / baseline:.0%}.")
    elif model > baseline:
        print(f"No. The size-only estimate missed by {model - baseline:.1f} fewer staff-months on average.")
    else:
        print("The two estimates tied on average.")


def staffing_answer(trials, top_count):
    print("\n2. Is the advice better than always assigning the top-rated people?")
    exact = [trial for trial in trials if trial[0]]
    print(f"Top-rated means the highest observed analyst and programmer capability ratings "
          f"together. {top_count} projects had that combination.")
    if not exact:
        print("The archive cannot establish a winner against that rule. None of those "
              "teams had a different staffing option with the same recorded project "
              "conditions and comparable size.")
    for label, group in (
        ("Top-rated teams", exact),
        ("Strongest available teams in the matched records", [t for t in trials if not t[0]]),
    ):
        if not group:
            continue
        print(f"\n{label}")
        print(f"Profiles where advice chose different staffing out of all matched profiles "
              f"— {sum(t[1] for t in group)} of {len(group)}.")
        print("Mean recorded outcomes, scaled to the same size within each comparison")
        observed = [
            tuple(mean(trial[index][j] for trial in group) for j in range(2))
            for index in (3, 2)
        ]
        for name, (effort, defects) in zip(("Staffing rule", "Model advice"), observed):
            print(f"  {name:<15} {effort:7.1f} staff-months, {defects:7.1f} defects")
        for label, baseline, advised in zip(("effort", "defects"), *observed):
            direction = "lower" if advised < baseline else "higher" if advised > baseline else "the same"
            print(f"With the advice, recorded {label} was {direction} on average.")
    if trials:
        print("The staffing comparison uses projects within a factor of two in size and "
              "assumes effort and defects scale in proportion to size. Recorded differences "
              "cannot establish what would happen after reassigning staff.")


def main():
    rows, factors = load_projects()
    fixed = [name for name in factors if name not in PEOPLE]
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[name] for name in fixed)].append(row)
    staffed = [row for row in rows if all(row[name] in RATING for name in PEOPLE)]
    top = tuple(max(capability(row)[i] for row in staffed) for i in range(len(PEOPLE)))
    errors = [], []
    trials = []
    for profile, held_out in groups.items():
        training = [row for key, group in groups.items() if key != profile for row in group]
        baseline = fit(training, (), EFFORT)
        full = fit(training, factors, EFFORT)
        for row in held_out:
            if row[EFFORT] is not None:
                for misses, predict in zip(errors, (baseline, full)):
                    misses.append(abs(predict(row) - row[EFFORT]))
        if None not in profile:
            trial = staffing_trial(held_out, training, factors, full, top)
            if trial is not None:
                trials.append(trial)

    print("NASA93 budget and staffing comparison")
    print(f"Historical test on {len(rows)} projects with recorded positive size. "
          "Each forecast uses only projects with a different set of non-staffing ratings.")
    print("Both effort estimates use the recorded code size as a stand-in for the planned size.")
    effort_answer(errors)
    staffing_answer(trials, sum(capability(row) == top for row in staffed))


if __name__ == "__main__":
    main()
