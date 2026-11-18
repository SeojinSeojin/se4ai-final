"""Compare budget estimates and check staffing evidence in NASA93."""

import csv
import math
from pathlib import Path
from statistics import mean, median

SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
CAPABILITY = ("acap", "pcap")
TOP = ("vh", "vh")
RATING_PENALTY = 3.0


def load_projects():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        columns = [name for name in reader.fieldnames if not name.endswith("X")]
        ratings = [name for name in columns if name[-1] not in "+-"]
        projects = []
        for raw in reader:
            project = {}
            for name in columns:
                value = raw[name].strip()
                project[name] = (
                    None if value in ("", "?")
                    else float(value) if name[0].isupper() else value
                )
            projects.append(project)
    return projects, ratings


def profile(project, columns):
    return tuple(project[name] for name in columns)


def fit_effort(training, ratings):
    """Fit a power law with optional ridge-shrunk categorical adjustments."""
    log_sizes = [math.log(row[SIZE]) for row in training]
    size_center = mean(log_sizes)
    log_efforts = [math.log(row[EFFORT]) for row in training]
    effort_center = mean(log_efforts)
    terms = [
        (name, level)
        for name in ratings
        for level in dict.fromkeys(row[name] for row in training)
        if any(row[name] != level for row in training)
    ]
    indicators = [[float(row[name] == level) for row in training]
                  for name, level in terms]
    frequencies = [mean(column) for column in indicators]
    columns = [[value - size_center for value in log_sizes]]
    columns.extend([value - frequency for value in column]
                   for column, frequency in zip(indicators, frequencies))
    # Leave the size slope unpenalized. Shrink adjustments for sparse ratings.
    denominators = [sum(value ** 2 for value in column) + (RATING_PENALTY if j else 0)
                    for j, column in enumerate(columns)]
    residuals = [value - effort_center for value in log_efforts]
    coefficients = [0.0] * len(columns)
    for _ in range(500):
        largest_change = 0.0
        for j, column in enumerate(columns):
            penalty = RATING_PENALTY if j else 0
            if denominators[j] == 0:
                continue
            change = (sum(x * error for x, error in zip(column, residuals))
                      - penalty * coefficients[j]) / denominators[j]
            coefficients[j] += change
            residuals = [error - change * x for x, error in zip(column, residuals)]
            largest_change = max(largest_change, abs(change))
        if largest_change < 1e-8:
            break

    def predict(project):
        estimate = effort_center + coefficients[0] * (
            math.log(project[SIZE]) - size_center
        )
        estimate += sum(
            coefficient * (float(project[name] == level) - frequency)
            for (name, level), frequency, coefficient
            in zip(terms, frequencies, coefficients[1:])
        )
        return math.exp(estimate)

    return predict


def effort_race(projects, ratings):
    groups = {}
    for row in projects:
        if row[SIZE] and row[SIZE] > 0 and row[EFFORT] and row[EFFORT] > 0:
            groups.setdefault(profile(row, ratings), []).append(row)
    labels = ("Fixed staff-months per thousand lines", "Flexible size-only estimate",
              "Size plus project ratings")
    errors = {label: [] for label in labels}
    for held_out, test in groups.items():
        training = [row for key, rows in groups.items() if key != held_out for row in rows]
        rate = median(row[EFFORT] / row[SIZE] for row in training)
        size_only = fit_effort(training, [])
        with_ratings = fit_effort(training, ratings)
        for row in test:
            predictions = (rate * row[SIZE], size_only(row), with_ratings(row))
            for label, prediction in zip(labels, predictions):
                errors[label].append(abs(prediction - row[EFFORT]))

    baseline, flexible, full = (mean(errors[label]) for label in labels)
    verdict = "Yes" if full < baseline else "No"
    print(f"1. Does adding project ratings beat the size rule of thumb? {verdict}.")
    print(f"   Tested on {sum(map(len, groups.values()))} historical projects. "
          "Projects with the same ratings were held out together.")
    for label, misses in errors.items():
        print(f"   {label}: average miss {mean(misses):,.1f} staff-months, "
              f"median miss {median(misses):,.1f}.")
    for label, reference in zip(labels, (baseline, flexible)):
        difference = reference - full
        if difference:
            direction = "lower" if difference > 0 else "higher"
            print(f"   Against the {label.lower()}, the average miss was "
                  f"{abs(difference) / reference:.0%} {direction}.")
        else:
            print(f"   The {label.lower()} tied on average error.")


def staffing_check(projects, ratings):
    context = [name for name in ratings if name not in CAPABILITY]
    eligible = [
        row for row in projects
        if all(row[name] is not None for name in context + list(CAPABILITY)
               + [SIZE, EFFORT, DEFECTS]) and row[SIZE] > 0
    ]
    top = [row for row in eligible if profile(row, CAPABILITY) == TOP]
    other = [row for row in eligible if profile(row, CAPABILITY) != TOP]
    # Each comparison uses a different lower-rated project.
    available = other.copy()
    pairs = []
    for case in top:
        candidates = [
            peer for peer in available
            if profile(peer, context) == profile(case, context)
            and max(peer[SIZE], case[SIZE]) <= 1.25 * min(peer[SIZE], case[SIZE])
        ]
        if candidates:
            peer = min(candidates, key=lambda row: abs(math.log(row[SIZE] / case[SIZE])))
            pairs.append((case, peer))
            available.remove(peer)

    print("\n2. Is the staffing advice better than always assigning the top-rated people?")
    print(f"   The records cannot establish that. Only {len(top)} of {len(eligible)} "
          "projects with complete staffing comparison data had the highest observed rating for both analysts "
          "and programmers.")
    print(f"   Found {len(pairs)} matched comparisons with the same other ratings "
          "and code sizes within 25% of each other.")
    if pairs:
        for measure, unit in ((EFFORT, "staff-months"), (DEFECTS, "recorded defects")):
            gap = median((case[measure] / case[SIZE]) - (peer[measure] / peer[SIZE])
                         for case, peer in pairs)
            print(f"   Median top-minus-other difference: {gap:+,.1f} "
                  f"{unit} per thousand lines.")
    print("   For sign-off, base the budget on the estimate that performed best above "
          "and review staffing against the project's risks. These records do not "
          "justify promising effort or defect savings from a staffing change.")


def main():
    projects, ratings = load_projects()
    effort_race(projects, ratings)
    staffing_check(projects, ratings)


if __name__ == "__main__":
    main()
