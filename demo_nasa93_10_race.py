"""Compare effort estimates and staffing choices on held-out NASA93 projects."""

import csv
from itertools import combinations
from math import exp, log, sqrt
from pathlib import Path
from statistics import mean, median

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
STAFF = ("acap", "pcap", "pcon", "apex", "plex", "ltex")
RATING = {value: rank for rank, value in enumerate(("vl", "l", "n", "h", "vh", "xh"))}


def load_projects():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        drivers = tuple(name for name in reader.fieldnames if not name.endswith(("X", "+", "-")))
        projects = []
        skipped = 0
        for raw in reader:
            row = {}
            for name in (*drivers, SIZE, EFFORT, DEFECTS):
                value = raw[name].strip()
                row[name] = (None if value in ("", "?")
                             else float(value) if name[0].isupper() else value)
            if any(row[name] is None for name in (SIZE, EFFORT, DEFECTS)) or row[SIZE] <= 0:
                skipped += 1
                continue
            projects.append(row)
    return projects, drivers, skipped


def fit(rows, outcome, drivers=()):
    """Fit log(1 + outcome) with log(size) and regularized project ratings."""
    features = [(name, level)
                for name in drivers if not name[0].isupper()
                for level in sorted({row[name] for row in rows if row[name] is not None})]
    numeric = {}
    for name in drivers:
        if name[0].isupper():
            values = [row[name] for row in rows if row[name] is not None]
            if values and max(values) > min(values):
                numeric[name] = mean(values), max(values) - min(values)

    def design(row):
        return [log(row[SIZE]),
                *((row[name] - center) / span if row[name] is not None else 0
                  for name, (center, span) in numeric.items()),
                *(float(row[name] == level) for name, level in features)]

    columns = list(zip(*(design(row) for row in rows)))
    centers = [mean(column) for column in columns]
    centered = [[value - center for value in column] for column, center in zip(columns, centers)]
    target = [log(1 + row[outcome]) for row in rows]
    average = mean(target)
    residual = [value - average for value in target]
    weights = [0.0] * len(columns)
    # Leave the size slope unpenalized in both models.
    denominators = [sum(x * x for x in col) + (5 if j else 0)
                    for j, col in enumerate(centered)]
    for _ in range(100):
        largest_change = 0
        for j, (column, denominator) in enumerate(zip(centered, denominators)):
            if not denominator:
                continue
            change = (sum(x * error for x, error in zip(column, residual))
                      - (5 * weights[j] if j else 0)) / denominator
            weights[j] += change
            residual = [error - change * x for error, x in zip(residual, column)]
            largest_change = max(largest_change, abs(change))
        if largest_change < 1e-8:
            break

    def predict(row):
        fitted = average + sum(weight * (value - center)
                               for weight, value, center in zip(weights, design(row), centers))
        return max(0.0, exp(fitted) - 1)

    return predict


def effort_race(projects, drivers):
    size_errors, model_errors = [], []
    for index, project in enumerate(projects):
        training = projects[:index] + projects[index + 1:]
        actual = project[EFFORT]
        size_errors.append(abs(fit(training, EFFORT)(project) - actual))
        model_errors.append(abs(fit(training, EFFORT, drivers)(project) - actual))

    baseline, model = mean(size_errors), mean(model_errors)
    answer = ("Yes on average." if model < baseline else
              "No on average." if model > baseline else "The two rules tied on average.")
    print("\n1. Does the estimate beat code size alone?")
    print(f"{answer} Average absolute error was {model:,.1f} staff-months with project")
    print(f"ratings and size, versus {baseline:,.1f} with size alone.")
    print(f"Median absolute error was {median(model_errors):,.1f} versus "
          f"{median(size_errors):,.1f} staff-months, respectively.")
    print("Both rules were refitted for each estimate using all the other projects.")


def staffing_race(projects, drivers):
    print("\n2. Is the advice better than always assigning the top-rated people?")
    print("Staff ratings cover analyst and programmer capability, staff continuity,")
    print("and application, platform, and language/tool experience.")
    complete = {i: tuple(RATING[row[name]] for name in STAFF)
                for i, row in enumerate(projects) if all(row[name] in RATING for name in STAFF)}
    if not complete:
        print("There are no projects with complete staff ratings for a comparison.")
        return
    top = tuple(map(max, zip(*complete.values())))
    supported = sum(ratings == top for ratings in complete.values())
    print(f"{supported} of {len(complete)} fully rated projects combined the highest observed")
    print("rating in every staff category. Assigning that combination to every")
    print("project cannot be evaluated directly from this history.")
    context = tuple(name for name in drivers if name not in STAFF)
    wins = losses = ties = agreements = 0
    reviewed = set()
    for i, j in combinations(complete, 2):
        left, right = projects[i], projects[j]
        if max(left[SIZE], right[SIZE]) > 2 * min(left[SIZE], right[SIZE]):
            continue
        if any(left[name] is None or left[name] != right[name] for name in context):
            continue
        left_rating, right_rating = sum(complete[i]), sum(complete[j])
        if left_rating == right_rating:
            continue
        training = [row for k, row in enumerate(projects) if k not in (i, j)]
        models = [fit(training, outcome, drivers) for outcome in (EFFORT, DEFECTS)]
        size_models = [fit(training, outcome) for outcome in (EFFORT, DEFECTS)]
        common_size = sqrt(left[SIZE] * right[SIZE])

        def forecast(row):
            profile = {**row, SIZE: common_size}
            return sum(log(1 + model(profile)) for model in models)

        def observed_score(row):
            return sum(log(1 + row[outcome]) - log(1 + baseline(row))
                       for outcome, baseline in zip((EFFORT, DEFECTS), size_models))

        reviewed.update((i, j))
        top_choice = left if left_rating > right_rating else right
        left_score, right_score = forecast(left), forecast(right)
        model_choice = top_choice
        if abs(left_score - right_score) > 1e-9:
            model_choice = left if left_score < right_score else right
        agreements += model_choice is top_choice
        difference = observed_score(top_choice) - observed_score(model_choice)
        if difference > 1e-9:
            wins += 1
        elif difference < -1e-9:
            losses += 1
        else:
            ties += 1

    print("As a historical check, we compared pairs with identical recorded nonstaff")
    print("ratings and code sizes within a factor of two. The ratings rule picked")
    print("the higher total staff rating. The model picked the lower combined")
    print("effort and defect forecast at a common size, with both projects held out.")
    print("We scored the choices on actual effort and defects after adjusting for size,")
    print("giving proportional differences in each outcome equal weight.")
    print(f"Across {wins + losses + ties} eligible pairs involving {len(reviewed)} projects,")
    print(f"the model won {wins}, lost {losses}, and tied {ties}.")
    print(f"The two rules chose the same project in {agreements} pairs.")
    if not reviewed:
        print("The historical check had no eligible pairs.")
    elif wins <= losses:
        print("The historical check showed no staffing advantage for the model.")
    else:
        print("The model won more pairs against the historical ratings rule.")
    print("Projects can appear in multiple pairs. These historical comparisons")
    print("cannot establish what would happen if a project changed its staffing.")


def main():
    projects, drivers, skipped = load_projects()
    print(f"NASA93 budget and staffing comparison | {len(projects)} historical projects")
    if skipped:
        print(f"Skipped {skipped} projects without usable size, effort, or defect data.")
    if len(projects) < 3:
        print("At least three usable projects are needed for the comparisons.")
        return
    effort_race(projects, drivers)
    staffing_race(projects, drivers)


if __name__ == "__main__":
    main()
