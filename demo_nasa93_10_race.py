"""Compare effort forecasts and backtest a staffing rule on NASA93 projects."""

import csv
from itertools import combinations
from math import exp, log, log2
from pathlib import Path
from statistics import linear_regression, mean, median

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
STAFF = ("acap", "pcap", "pcon", "apex", "plex", "ltex")
LEVEL = {rating: index for index, rating in enumerate("vl l n h vh xh".split())}


def load_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = [name for name in reader.fieldnames if not name.endswith("X")]
        drivers = tuple(name for name in columns
                        if not name.endswith(("+", "-")))
        projects = []
        for raw in reader:
            row = {}
            for name in columns:
                value = raw[name].strip()
                row[name] = (None if value in ("", "?") else
                             float(value) if name[0].isupper() else value)
            if row[SIZE] is not None and row[SIZE] > 0:
                projects.append(row)
    return projects, drivers


def rating_gap(left, right):
    if left is None or right is None:
        return 1
    if left in LEVEL and right in LEVEL:
        return abs(LEVEL[left] - LEVEL[right])
    return int(left != right)


def distance(left, right, drivers):
    return (3 * abs(log2(left[SIZE] / right[SIZE])) +
            sum(rating_gap(left[name], right[name]) for name in drivers))


def fit(training, outcome):
    # Estimate the size trend first, then learn local corrections to it.
    usable = [row for row in training if row[outcome] is not None
              and row[outcome] >= 0]
    log_sizes = [log(row[SIZE]) for row in usable]
    log_outcomes = [log(1 + row[outcome]) for row in usable]
    slope, intercept = linear_regression(log_sizes, log_outcomes)
    residuals = [
        (row, actual - intercept - slope * size)
        for row, actual, size in zip(usable, log_outcomes, log_sizes)
    ]
    return slope, intercept, residuals


def predict(model, project, drivers):
    slope, intercept, residuals = model
    size_estimate = intercept + slope * log(project[SIZE])
    nearest = sorted(residuals, key=lambda pair: distance(project, pair[0], drivers))[:5]
    adjustment = median(residual for _, residual in nearest)
    return max(0, exp(size_estimate) - 1), max(0, exp(size_estimate + adjustment) - 1)


def effort_race(projects, drivers):
    size_errors, detailed_errors = [], []
    for index, project in enumerate(projects):
        if project[EFFORT] is None:
            continue
        training = projects[:index] + projects[index + 1:]
        baseline, detailed = predict(fit(training, EFFORT), project, drivers)
        size_errors.append(abs(baseline - project[EFFORT]))
        detailed_errors.append(abs(detailed - project[EFFORT]))

    size_mae, detailed_mae = mean(size_errors), mean(detailed_errors)
    verdict = ("Yes" if detailed_mae < size_mae else
               "No" if detailed_mae > size_mae else "They tied")
    print("Does the estimate beat code size alone?")
    print(f"{verdict} on average absolute budget error across {len(size_errors)} "
          "projects, each forecast using only the other projects.")
    print(f"  Code size alone       {size_mae:8.1f} staff-months off on average")
    print(f"  Size and project ratings {detailed_mae:5.1f} staff-months off on average")
    print(f"  Typical miss (median) was {median(size_errors):.1f} with size alone "
          f"and {median(detailed_errors):.1f} with project ratings.")


def staffing_score(project):
    return sum(LEVEL[project[name]] for name in STAFF)


def staffing_pairs(projects, context):
    # Match without using outcomes, and use each project in at most one pair.
    eligible = [i for i, row in enumerate(projects)
                if all(row[name] in LEVEL for name in STAFF)
                and row[EFFORT] is not None and row[DEFECTS] is not None]
    candidates = []
    for i, j in combinations(eligible, 2):
        left, right = projects[i], projects[j]
        ratio = left[SIZE] / right[SIZE]
        if 2 / 3 <= ratio <= 1.5 and staffing_score(left) != staffing_score(right):
            gap = distance(left, right, context)
            if gap <= 3:
                candidates.append((gap, i, j))
    used = set()
    for _, i, j in sorted(candidates):
        if i not in used and j not in used:
            used.update((i, j))
            yield i, j


def burden(effort, defects, size, typical_effort, typical_defects):
    # Equal weight to staff-months and defects per thousand lines of code,
    # expressed as multiples of their respective training-set medians.
    return effort / size / typical_effort + defects / size / typical_defects


def staffing_race(projects, drivers):
    context = tuple(name for name in drivers if name not in STAFF)
    wins = losses = ties = agreements = 0
    for i, j in staffing_pairs(projects, context):
        options = [projects[i], projects[j]]
        training = [row for index, row in enumerate(projects) if index not in (i, j)]
        effort_model = fit(training, EFFORT)
        defect_model = fit(training, DEFECTS)
        typical = [median(row[outcome] / row[SIZE] for row in training
                          if row[outcome] is not None) for outcome in (EFFORT, DEFECTS)]

        def predicted_burden(project):
            effort = predict(effort_model, project, drivers)[1]
            defects = predict(defect_model, project, drivers)[1]
            return burden(effort, defects, project[SIZE], *typical)

        top_rated = max(options, key=staffing_score)
        advised = min(options, key=predicted_burden)
        if advised is top_rated:
            agreements += 1
            continue
        advised_result = burden(advised[EFFORT], advised[DEFECTS], advised[SIZE], *typical)
        baseline_result = burden(top_rated[EFFORT], top_rated[DEFECTS],
                                 top_rated[SIZE], *typical)
        wins += advised_result < baseline_result
        losses += advised_result > baseline_result
        ties += advised_result == baseline_result

    print("\nIs the staffing advice better than always picking the top-rated people?")
    if wins > losses:
        print("It won more often in this historical comparison. The data cannot "
              "tell us whether switching teams would improve a new project.")
    else:
        print("This historical comparison gives no edge to the staffing advice.")
    print(f"  Across {agreements + wins + losses + ties} pairs of similar projects, "
          f"the rules agreed {agreements} times.")
    print(f"  Where they differed, the advice won {wins}, lost {losses}, and tied {ties}.")
    print("  Each pair was held out of training. The baseline picked the higher "
          "combined personnel ratings among the two observed teams.")
    print("  The advice picked the lower predicted combination of effort and defects "
          "per thousand lines of code, giving both equal weight relative to typical rates.")
    print("  These projects used different teams. The records cannot show what "
          "the same project would have cost or how many defects it would have had "
          "with a different team.")


def main():
    projects, drivers = load_projects()
    effort_race(projects, drivers)
    staffing_race(projects, drivers)


if __name__ == "__main__":
    main()
