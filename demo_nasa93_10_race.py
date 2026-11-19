"""Compare effort estimates and staffing advice on the NASA93 project records."""

import csv
import math
from pathlib import Path
from statistics import mean, median


SIZE = "Kloc+"
EFFORT = "Effort-"
DEFECTS = "Defects-"
CAPABILITY = ("acap", "pcap")
TOP = ("vh", "vh")


def read_projects(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source, skipinitialspace=True)
        projects = []
        for row in reader:
            project = {}
            for name, raw in row.items():
                if name.endswith("X"):
                    continue
                value = raw.strip()
                project[name] = (
                    None if value == "?" else float(value) if name[0].isupper() else value
                )
            projects.append(project)
    return projects


class LogModel:
    """Ridge regression on log outcomes, solved by coordinate descent."""

    def __init__(self, projects, outcome, drivers, penalty):
        self.categories = [
            (name, value)
            for name in drivers
            for value in sorted({row[name] for row in projects}, key=str)
        ]
        features = [self.features(row) for row in projects]
        columns = list(zip(*features))
        self.centers = [mean(column) for column in columns]
        targets = [math.log1p(row[outcome]) for row in projects]
        self.intercept = mean(targets)
        residuals = [target - self.intercept for target in targets]
        centered = [
            [value - center for value in column]
            for column, center in zip(columns, self.centers)
        ]
        denominators = [
            sum(value * value for value in column) + penalty for column in centered
        ]
        self.weights = [0.0] * len(columns)
        for _ in range(200):
            largest_change = 0.0
            for index, column in enumerate(centered):
                if not denominators[index]:
                    continue
                weight = self.weights[index]
                change = (
                    sum(value * error for value, error in zip(column, residuals))
                    - penalty * weight
                ) / denominators[index]
                self.weights[index] += change
                for i, value in enumerate(column):
                    residuals[i] -= change * value
                largest_change = max(largest_change, abs(change))
            if largest_change < 1e-8:
                break

    def features(self, row):
        return [math.log1p(row[SIZE])] + [
            float(row[name] == value) for name, value in self.categories
        ]

    def predict(self, row):
        log_estimate = self.intercept + sum(
            weight * (value - center)
            for weight, value, center in zip(
                self.weights, self.features(row), self.centers
            )
        )
        return max(0.0, math.expm1(log_estimate))


def capability(row):
    return tuple(row[name] for name in CAPABILITY)


def staffing_predictions(project, training, effort, defects):
    options = {capability(row) for row in training}
    estimates = {}
    for option in sorted(options):
        scenario = dict(project)
        scenario.update(zip(CAPABILITY, option))
        estimates[option] = effort.predict(scenario), defects.predict(scenario)
    top_effort, top_defects = estimates[TOP]
    # Require lower estimated effort and defects before departing from the baseline.
    improvements = [
        (candidate_effort, candidate_defects)
        for candidate_effort, candidate_defects in estimates.values()
        if candidate_effort < top_effort and candidate_defects < top_defects
    ]
    return estimates[TOP], min(improvements, default=estimates[TOP])


def main():
    projects = read_projects(Path(__file__).resolve().parent / "data" / "nasa93dem.csv")
    projects = [
        row for row in projects
        if all(row[name] is not None for name in (SIZE, EFFORT, DEFECTS, *CAPABILITY))
        and row[SIZE] > 0
    ]
    drivers = [name for name in projects[0] if name[0].islower()]
    errors = []
    staffing = []
    # The project being scored supplies inputs only. Its outcomes stay out of training.
    for index, project in enumerate(projects):
        training = projects[:index] + projects[index + 1:]
        size_only = LogModel(training, EFFORT, [], penalty=0)
        effort = LogModel(training, EFFORT, drivers, penalty=5)
        defects = LogModel(training, DEFECTS, drivers, penalty=5)
        rate = median(row[EFFORT] / row[SIZE] for row in training)
        errors.append((
            abs(rate * project[SIZE] - project[EFFORT]),
            abs(size_only.predict(project) - project[EFFORT]),
            abs(effort.predict(project) - project[EFFORT]),
            abs(defects.predict(project) - project[DEFECTS]),
        ))
        if any(capability(row) == TOP for row in training):
            staffing.append(staffing_predictions(project, training, effort, defects))

    proportional, size_only, richer, defect_error = map(mean, zip(*errors))
    print(f"Budget estimate | {len(projects)} projects, held out one at a time")
    print("Average absolute budget miss (staff-months, lower is better)")
    print(f"  Fixed staff-months per thousand lines of code  {proportional:,.1f}")
    print(f"  Size-only estimate with a fitted curve         {size_only:,.1f}")
    print(f"  Size plus project and personnel ratings       {richer:,.1f}")
    best_baseline = min(proportional, size_only)
    change = (best_baseline - richer) / best_baseline if best_baseline else 0
    answer = "Yes" if richer < best_baseline else "No"
    print(f"Answer. {answer}. The estimate using ratings missed by {richer:,.1f} "
          f"staff-months versus {best_baseline:,.1f} for the better size-only rule."
          + (f" Average error fell by {change:.0%}." if change > 0 else ""))
    print()

    changed = sum(top != advice for top, advice in staffing)
    top_projects = [row for row in projects if capability(row) == TOP]
    context = [name for name in drivers if name not in CAPABILITY]
    comparable = sum(
        any(
            capability(other) != TOP
            and 0.5 <= other[SIZE] / row[SIZE] <= 2
            and all(row[name] == other[name] for name in context)
            for other in projects
        )
        for row in top_projects
    )

    print("Staffing advice | Compare analyst and programmer capability ratings")
    print("The baseline assigns both roles the highest rating observed ('very high').")
    print("The advice keeps other ratings fixed and changes the two capability ratings")
    print("only when a historically observed pair predicts lower effort and fewer defects.")
    if staffing:
        effort_savings = mean(top[0] - advice[0] for top, advice in staffing)
        defect_savings = mean(top[1] - advice[1] for top, advice in staffing)
        print(f"The models favored a different pair on {changed} of {len(staffing)} projects.")
        print(f"Across those {len(staffing)} projects, projected savings averaged "
              f"{effort_savings:,.1f} staff-months and {defect_savings:,.2f} defects per project.")
    print(f"The defect model missed by {defect_error:,.0f} defects on average "
          "when tested with actual staffing.")
    print(f"Only {len(top_projects)} projects had both top ratings. Of those, "
          f"{comparable} had a project with different capability ratings, matching other "
          "ratings, and within a factor of two in code size.")
    print("Answer. The model suggests alternatives, but these historical records do "
          "not establish that the advice beats staffing both roles with top-rated people.")


if __name__ == "__main__":
    main()
