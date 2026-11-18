"""Compare effort forecasts and staffing policies on NASA93."""

from collections import Counter
from math import exp, expm1, log
from pathlib import Path
from random import Random
from statistics import mean, median

import ezr


RATINGS = {label: rank for rank, label in enumerate(("vl", "l", "n", "h", "vh", "xh"))}
STAFF = ("acap", "pcap", "apex", "plex", "ltex")
FOLDS = 10


def rating(value):
    return None if value == "?" else RATINGS[value]


class LogModel:
    """Fit log outcomes by least squares, shrinking the rating coefficients."""

    def __init__(self, inputs, outcomes):
        self.columns = []
        predictors = []
        for index, values in enumerate(zip(*inputs)):
            summary = ezr.adds(value for value in values if value is not None)
            if not summary.sd:
                continue
            self.columns.append((index, summary.mu, summary.sd))
            predictors.append([
                0.0 if value is None else (value - summary.mu) / summary.sd
                for value in values
            ])

        self.intercept = mean(map(log, outcomes))
        residuals = [log(outcome) - self.intercept for outcome in outcomes]
        self.weights = [0.0] * len(predictors)
        for _ in range(500):
            largest_change = 0.0
            for j, (column, (index, _, _)) in enumerate(zip(predictors, self.columns)):
                # The size coefficient is unpenalized in both forecasts.
                penalty = 0 if index == 0 else 0.1 * len(inputs)
                squares = sum(value * value for value in column)
                gradient = sum(value * err for value, err in zip(column, residuals))
                change = (gradient - penalty * self.weights[j]) / (squares + penalty)
                self.weights[j] += change
                largest_change = max(largest_change, abs(change))
                residuals = [err - change * value for err, value in zip(residuals, column)]
            if largest_change < 1e-9:
                break

    def predict(self, inputs):
        return self.intercept + sum(
            weight * (inputs[i] - center) / scale
            for weight, (i, center, scale) in zip(self.weights, self.columns)
            if inputs[i] is not None
        )


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    source = ezr.csv(str(path))
    names = next(source)
    schema = ezr.Tbl([names])
    size, effort, defects = map(names.index, ("Kloc+", "Effort-", "Defects-"))
    staff = tuple(map(names.index, STAFF))
    context = [col.at for col in schema.x if col.at not in staff]

    projects = [
        ((log(row[size]), *(rating(row[i]) for i in context),
          *(rating(row[i]) for i in staff)), row[effort], row[defects])
        for row in source
        if all(row[i] != "?" and row[i] > 0 for i in (size, effort, defects))
    ]
    Random(93).shuffle(projects)

    size_errors, full_errors, defect_errors = [], [], []
    effort_deltas, defect_deltas = [], []
    top_examples = 0
    for fold in range(FOLDS):
        train = [p for j, p in enumerate(projects) if j % FOLDS != fold]
        test = projects[fold::FOLDS]
        inputs, efforts, defect_counts = zip(*train)
        size_model = LogModel([x[:1] for x in inputs], efforts)
        effort_model = LogModel(inputs, efforts)
        defect_model = LogModel(inputs, defect_counts)

        # Only consider combinations that recur in the training projects.
        profiles = [x[-len(staff):] for x in inputs if None not in x[-len(staff):]]
        top = tuple(max(values) for values in zip(*profiles))
        candidates = sorted(profile for profile, count in Counter(profiles).items() if count >= 2)

        for x, actual_effort, actual_defects in test:
            size_errors.append(abs(exp(size_model.predict(x)) - actual_effort))
            full_errors.append(abs(exp(effort_model.predict(x)) - actual_effort))
            defect_errors.append(abs(exp(defect_model.predict(x)) - actual_defects))
            top_examples += x[-len(staff):] == top

            # Hold code size and project conditions fixed for both policies.
            fixed = x[:-len(staff)]

            def forecasts(profile):
                scenario = fixed + profile
                return effort_model.predict(scenario), defect_model.predict(scenario)

            # Equal weight on proportional changes in effort and defects.
            advised_effort, advised_defects = min(map(forecasts, candidates), key=sum)
            top_effort, top_defects = forecasts(top)
            effort_deltas.append(advised_effort - top_effort)
            defect_deltas.append(advised_defects - top_defects)

    size_mae, full_mae = mean(size_errors), mean(full_errors)
    answer = "Yes" if full_mae < size_mae else "No"
    print(f"1. Does the effort estimate beat code size alone? {answer} on this historical test.")
    print(f"   {len(projects)} projects, each forecast by models fitted without that project.")
    print(f"   Average miss: {size_mae:,.1f} staff-months from code size alone "
          f"(a fitted size-to-effort curve), versus {full_mae:,.1f} using size and project ratings.")
    print(f"   Median miss: {median(size_errors):,.1f} versus "
          f"{median(full_errors):,.1f} staff-months, respectively.")
    print(f"   The size-and-ratings estimate was closer on "
          f"{sum(full < size for full, size in zip(full_errors, size_errors))} "
          f"of {len(projects)} projects.")

    print("\n2. Is the staffing advice better than assigning top-rated people everywhere?")
    print("   The historical data cannot establish that.")
    print("   Top staffing uses the highest training rating for each capability and experience "
          "factor.")
    print(f"   {top_examples} of {len(projects)} held-out projects actually used that combination "
          "under their fold's definition.")
    print("   The advice chooses among combinations seen at least twice in training and "
          "weighs proportional changes in effort and defects equally.")
    effort_change = 100 * expm1(mean(effort_deltas))
    defect_change = 100 * expm1(mean(defect_deltas))
    effort_direction = "less" if effort_change <= 0 else "more"
    defect_direction = "fewer" if defect_change <= 0 else "more"
    print("   At the same size and project conditions, the models project "
          f"{abs(effort_change):.1f}% {effort_direction} effort and "
          f"{abs(defect_change):.1f}% {defect_direction} defects for the advice versus top staffing "
          "(geometric average across projects).")
    print(f"   For actual staffing, the defect forecast missed by "
          f"{mean(defect_errors):,.0f} defects on average.")
    print("   Each project records one staffing choice. The policy comparison is a model "
          "projection, and the data do not measure what would happen if staffing changed.")


if __name__ == "__main__":
    main()
