"""Compare effort estimates and staffing choices on historical NASA93 projects."""
import csv
import math
from pathlib import Path
from statistics import mean, median

SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
STAFF = ("acap", "pcap")
RATINGS = {rating: rank for rank, rating in enumerate(("vl", "l", "n", "h", "vh", "xh"))}


def load_projects():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        inputs = [name for name in reader.fieldnames if not name.endswith(("X", "+", "-"))]
        projects = []
        for raw in reader:
            row = {}
            for name, value in raw.items():
                if name.endswith("X"):
                    continue
                value = value.strip()
                row[name] = None if value == "?" else float(value) if name[0].isupper() else value
            if row[SIZE] is not None and row[SIZE] > 0:
                projects.append(row)
    return projects, inputs


def difference(a, b):
    if a is None or b is None:
        return 0.5
    if a in RATINGS and b in RATINGS:
        return abs(RATINGS[a] - RATINGS[b]) / (len(RATINGS) - 1)
    return float(a != b)


def context_distance(a, b, inputs):
    return mean(difference(a[name], b[name]) for name in inputs)


def fit_size_rule(rows, outcome):
    """Fit a power law to size using ordinary least squares on the log scale."""
    xs = [math.log(row[SIZE]) for row in rows]
    ys = [math.log1p(row[outcome]) for row in rows]
    x_center, y_center = mean(xs), mean(ys)
    spread = sum((x - x_center) ** 2 for x in xs)
    slope = sum((x - x_center) * (y - y_center) for x, y in zip(xs, ys)) / spread if spread else 0

    def predict(row):
        return y_center + slope * (math.log(row[SIZE]) - x_center)

    return predict


def fit_adjusted_rule(rows, outcome, inputs, staff=()):
    size_rule = fit_size_rule(rows, outcome)
    residuals = [math.log1p(row[outcome]) - size_rule(row) for row in rows]

    def predict(project):
        def distance(peer):
            size_gap = abs(math.log(project[SIZE] / peer[SIZE]))
            context_gap = context_distance(project, peer, inputs)
            staff_gap = context_distance(project, peer, staff) if staff else 0
            return size_gap + context_gap + staff_gap

        neighbors = sorted(range(len(rows)), key=lambda i: distance(rows[i]))[:7]
        return size_rule(project) + median(residuals[i] for i in neighbors)

    return size_rule, predict


def compare_estimates(projects, inputs):
    rows = [row for row in projects if row[EFFORT] is not None]
    errors = [[], []]
    for index, project in enumerate(rows):
        training = rows[:index] + rows[index + 1:]
        for scores, estimator in zip(errors, fit_adjusted_rule(training, EFFORT, inputs)):
            estimate = max(0, math.expm1(estimator(project)))
            scores.append(abs(estimate - project[EFFORT]))

    size_error, adjusted_error = map(mean, errors)
    print("Does the effort estimate beat using code size alone?")
    print(f"Across {len(rows)} projects, each estimated using only the other projects:")
    print(f"  Code size alone                 {size_error:8,.1f} staff-months average error")
    print(f"  Code size and project ratings   {adjusted_error:8,.1f} staff-months average error")
    print(f"  Median error was {median(errors[0]):,.1f} versus {median(errors[1]):,.1f} staff-months.")
    if adjusted_error < size_error:
        print(f"Yes on average. The typical error measured by the mean fell by "
              f"{size_error - adjusted_error:,.1f} staff-months.")
    elif adjusted_error > size_error:
        print(f"No on average. Adding project ratings raised mean error by "
              f"{adjusted_error - size_error:,.1f} staff-months.")
    else:
        print("The two estimates tied on average.")


def staffing_score(row):
    return sum(RATINGS[row[name]] for name in STAFF)


def matched_pairs(rows, context):
    """Select disjoint, similar project pairs before looking at outcomes."""
    candidates = []
    for i, first in enumerate(rows):
        for j in range(i + 1, len(rows)):
            second = rows[j]
            if staffing_score(first) == staffing_score(second):
                continue
            size_gap = abs(math.log(first[SIZE] / second[SIZE]))
            context_gap = context_distance(first, second, context)
            if size_gap <= math.log(1.5) and context_gap <= 0.15:
                candidates.append((size_gap + context_gap, i, j))
    used, pairs = set(), []
    for _, i, j in sorted(candidates):
        if i not in used and j not in used:
            used.update((i, j))
            pairs.append((i, j))
    return pairs


def compare_staffing(projects, inputs):
    context = [name for name in inputs if name not in STAFF]
    rows = [
        row for row in projects
        if all(row[name] in RATINGS for name in STAFF)
        and all(row[name] is not None for name in (EFFORT, DEFECTS))
    ]
    print("\nIs the staffing advice better than picking the highest-rated people?")
    pairs = matched_pairs(rows, context)
    if not pairs:
        print("The data has no comparable project pairs with different staffing scores.")
        return

    higher_rated, advised = [], []
    for i, j in pairs:
        options = (rows[i], rows[j])
        top = max(options, key=staffing_score)
        training = [row for index, row in enumerate(rows) if index not in (i, j)]
        predictors = [fit_adjusted_rule(training, name, context, STAFF)[1]
                      for name in (EFFORT, DEFECTS)]
        # Compare both staffing options for the same brief, whichever project anchors it.
        def predicted_score(staffing):
            return mean(
                sum(predict(brief | {name: staffing[name] for name in STAFF})
                    for predict in predictors)
                for brief in options
            )

        choice = min((top, next(row for row in options if row is not top)), key=predicted_score)
        higher_rated.append(top)
        advised.append(choice)

    changed = sum(top is not choice for top, choice in zip(higher_rated, advised))
    print(f"Compared {len(pairs)} pairs of historical projects with similar size and other ratings.")
    print("The benchmark adds analyst and programmer capability ratings and picks the higher total.")
    print("The advice weighs proportional changes in effort and defects equally. "
          "It learns from projects outside each pair.")
    print(f"The advice chose a different staffing profile in {changed} pairs.")
    averages = []
    for label, selected in (("Higher-rated staffing", higher_rated), ("Model's staffing advice", advised)):
        effort = mean(row[EFFORT] for row in selected)
        defects = mean(row[DEFECTS] for row in selected)
        averages.append((effort, defects))
        print(f"  {label:<24} {effort:>8,.1f} staff-months and {defects:>8,.1f} defects per project")

    baseline, model = averages
    if model == baseline:
        print("The two approaches tied on both outcomes.")
    elif all(a < b for a, b in zip(model, baseline)):
        print("Yes in this historical comparison. The advice was associated with lower effort and fewer defects.")
    elif all(a <= b for a, b in zip(model, baseline)):
        print("Yes in this historical comparison. The advice improved at least one outcome.")
    elif all(a >= b for a, b in zip(model, baseline)):
        print("No in this historical comparison. The higher-rating rule had better results.")
    else:
        print("The historical results show a trade-off between effort and defects.")
    print("This test uses outcomes from comparable projects that actually ran. "
          "It cannot tell us what would happen if every project got the highest possible ratings "
          "or if the same project changed teams.")


def main():
    projects, inputs = load_projects()
    compare_estimates(projects, inputs)
    compare_staffing(projects, inputs)


if __name__ == "__main__":
    main()
