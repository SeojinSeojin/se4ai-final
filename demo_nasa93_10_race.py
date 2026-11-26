"""Compare NASA93 effort estimates and staffing choices on held-out projects."""

import csv
from collections import defaultdict
from math import exp, log
from pathlib import Path
from statistics import geometric_mean, mean, median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
PEOPLE = ("acap", "pcap", "pcon", "apex", "plex", "ltex")
RATINGS = {level: rank for rank, level in enumerate(("vl", "l", "n", "h", "vh", "xh"))}


def load_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        fields = [name for name in reader.fieldnames if not name.endswith("X")]
        drivers = [name for name in fields if not name.endswith(("+", "-"))]
        projects = []
        for record in reader:
            row = {}
            for name in fields:
                value = record[name].strip()
                row[name] = (None if value in ("", "?") else
                             float(value) if name[0].isupper() else RATINGS[value])
            if row[SIZE] and row[SIZE] > 0:
                projects.append(row)
    return projects, drivers


def fit(train, features, outcome, penalty):
    """Fit log outcomes by ridge regression, with a free intercept."""
    examples = [row for row in train if row[outcome] is not None]

    def value(row, name):
        return log(row[name]) if name == SIZE else row[name]

    centers = []
    for name in features:
        observed = [value(row, name) for row in examples if row[name] is not None]
        centers.append(mean(observed) if observed else 0.0)

    def inputs(row):
        return [value(row, name) - center if row[name] is not None else 0.0
                for name, center in zip(features, centers)]

    columns = list(zip(*(inputs(row) for row in examples)))
    targets = [log(row[outcome]) for row in examples]
    intercept = mean(targets)
    residuals = [target - intercept for target in targets]
    weights = [0.0] * len(features)
    denominators = [sum(x * x for x in column) + penalty for column in columns]
    for _ in range(250):
        largest_update = 0.0
        for j, (column, denominator) in enumerate(zip(columns, denominators)):
            if denominator == 0:
                continue
            update = (sum(x * error for x, error in zip(column, residuals))
                      - penalty * weights[j]) / denominator
            weights[j] += update
            largest_update = max(largest_update, abs(update))
            for i, x in enumerate(column):
                residuals[i] -= update * x
        if largest_update < 1e-9:
            break

    def predict_log(row):
        return intercept + sum(x * weight for x, weight in zip(inputs(row), weights))

    return predict_log


def staffing_comparison(test, size_models, full_models):
    """Choose among staffing profiles recorded under the held-out conditions."""
    options = [row for row in test if all(row[name] is not None for name in PEOPLE)]
    profiles = {tuple(row[name] for name in PEOPLE) for row in options}
    if len(profiles) < 2:
        return None
    common_size = exp(median(log(row[SIZE]) for row in options))

    def size_gap(row):
        return abs(log(row[SIZE] / common_size))

    def advice_score(row):
        at_common_size = {**row, SIZE: common_size}
        return mean(model(at_common_size) for model in full_models)

    # Break ties using size alone, before looking up the recorded outcomes.
    top = min(options, key=lambda row: (-sum(row[name] for name in PEOPLE), size_gap(row)))
    advised = min(options, key=lambda row: (advice_score(row), size_gap(row)))
    outcomes = (EFFORT, DEFECTS)
    if any(row[name] is None for row in (top, advised) for name in outcomes):
        return None
    # Compare observed outcomes after removing the size effect learned on training data.
    ratios = tuple(
        exp(log(advised[name]) - model(advised) - log(top[name]) + model(top))
        for name, model in zip(outcomes, size_models)
    )
    return advised is top, ratios


def main():
    projects, drivers = load_projects()
    groups = defaultdict(list)
    for row in projects:
        groups[tuple(row[name] for name in drivers if name not in PEOPLE)].append(row)

    size_errors, full_errors, comparisons = [], [], []
    for key, test in groups.items():
        train = [row for other, group in groups.items() if other != key for row in group]
        size_models = [fit(train, (SIZE,), goal, 0.0) for goal in (EFFORT, DEFECTS)]
        full_models = [fit(train, (SIZE, *drivers), goal, 10.0) for goal in (EFFORT, DEFECTS)]
        for row in test:
            if row[EFFORT] is not None:
                size_errors.append(abs(exp(size_models[0](row)) - row[EFFORT]))
                full_errors.append(abs(exp(full_models[0](row)) - row[EFFORT]))
        comparison = staffing_comparison(test, size_models, full_models)
        if comparison is not None:
            comparisons.append(comparison)

    baseline_error, model_error = mean(size_errors), mean(full_errors)
    print("NASA93 budget and staffing comparison")
    print(f"Each of the {len(groups)} sets of matching non-staffing ratings was held out")
    print("in turn, so its projects' outcomes were unseen when fitting the estimates.")
    print()
    print("1. Does the effort estimate beat code size alone?")
    answer = "Yes" if model_error < baseline_error else "No" if model_error > baseline_error else "A tie"
    print(f"   {answer} on average across {len(size_errors)} historical projects.")
    print(f"   Code size alone (a fitted size-to-effort curve): {baseline_error:,.1f} staff-months off.")
    print(f"   Code size plus project ratings: {model_error:,.1f} staff-months off.")
    print(f"   Typical error (median): {median(size_errors):,.1f} staff-months for size alone, "
          f"{median(full_errors):,.1f} with project ratings.")
    print()
    print("2. Is the advice better than always staffing with top-rated people?")
    highest = {name: max(row[name] for row in projects if row[name] is not None)
               for name in PEOPLE}
    all_top = sum(all(row[name] == highest[name] for name in PEOPLE) for row in projects)
    print(f"   Inconclusive for an always-top policy. {all_top} of {len(projects)} projects")
    print("   had the highest recorded rating on every staffing measure at once.")
    if comparisons:
        print(f"   A historical comparison was possible in {len(comparisons)} sets with matching")
        print("   project conditions and different staffing profiles. The rule of thumb adds")
        print("   the six staffing ratings. The advice gives equal weight to proportional")
        print("   changes in predicted effort and defects at the same code size.")
        same = sum(same for same, _ in comparisons)
        effort, defects = (geometric_mean(values) for values in
                           zip(*(ratios for _, ratios in comparisons)))
        print(f"   Both rules picked the same project in {same} of those sets.")
        print("   After adjusting for size, the advice's picks recorded")
        print(f"   {effort:.0%} of the highest-rated picks' effort and {defects:.0%} of their defects.")
    print("   These records show associations. The effect of reassigning staff remains unknown.")


if __name__ == "__main__":
    main()
