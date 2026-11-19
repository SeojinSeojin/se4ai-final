"""Compare effort estimates and staffing choices on historical NASA projects."""

import csv
import math
from pathlib import Path
from statistics import mean, median

SIZE = "Kloc+"
EFFORT = "Effort-"
DEFECTS = "Defects-"
STAFF = ("acap", "pcap")
RATINGS = dict(zip(("vl", "l", "n", "h", "vh", "xh"), range(-2, 4)))
RIDGE_PENALTY = 5


def read_projects():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    with path.open(newline="") as source:
        reader = csv.DictReader(source)
        drivers = tuple(name for name in reader.fieldnames if name[-1] not in "+-X")
        columns = (SIZE, EFFORT, DEFECTS, *drivers)
        projects = []
        for record in reader:
            project = {}
            for name in columns:
                value = record[name].strip()
                project[name] = (
                    None if value == "?" else
                    float(value) if name[0].isupper() else RATINGS[value]
                )
            if project[SIZE] is not None and project[SIZE] > 0:
                projects.append(project)
    return projects, drivers


def solve(matrix, rhs):
    """Solve the small normal-equation system by pivoted elimination."""
    rows = [row + [value] for row, value in zip(matrix, rhs)]
    for column in range(len(rows)):
        pivot = max(range(column, len(rows)), key=lambda i: abs(rows[i][column]))
        rows[column], rows[pivot] = rows[pivot], rows[column]
        divisor = rows[column][column]
        if abs(divisor) < 1e-12:
            raise ValueError("The regression inputs do not have enough variation.")
        rows[column] = [value / divisor for value in rows[column]]
        for i, row in enumerate(rows):
            if i != column:
                factor = row[column]
                rows[i] = [a - factor * b for a, b in zip(row, rows[column])]
    return [row[-1] for row in rows]


def fit(projects, drivers, outcome):
    training = [project for project in projects if project[outcome] is not None]
    defaults = {}
    for name in drivers:
        observed = [project[name] for project in training if project[name] is not None]
        defaults[name] = median(observed) if observed else 0

    def inputs(project):
        ratings = [project[name] if project[name] is not None else defaults[name]
                   for name in drivers]
        return [1, math.log(project[SIZE]), *ratings]

    columns = list(zip(*(inputs(project) for project in training)))
    # Log1p also permits recorded outcomes of zero.
    targets = [math.log1p(project[outcome]) for project in training]
    matrix = [[sum(a * b for a, b in zip(left, right)) for right in columns]
              for left in columns]
    for i in range(2, len(matrix)):
        matrix[i][i] += RIDGE_PENALTY
    weights = solve(matrix, [sum(x * y for x, y in zip(column, targets))
                             for column in columns])

    def predict(project):
        return max(0, math.expm1(sum(w * x for w, x in zip(weights, inputs(project)))))

    return predict


def effort_race(projects, drivers):
    errors = [[], [], []]
    for i, project in enumerate(projects):
        actual = project[EFFORT]
        if actual is None:
            continue
        training = projects[:i] + projects[i + 1:]
        rate = median(row[EFFORT] / row[SIZE] for row in training
                      if row[EFFORT] is not None)
        estimates = (project[SIZE] * rate, fit(training, (), EFFORT)(project),
                     fit(training, drivers, EFFORT)(project))
        for bucket, estimate in zip(errors, estimates):
            bucket.append(abs(actual - estimate))

    print("1. Does the effort estimate beat code size alone?")
    print(f"   Average miss across {len(errors[0])} projects, in staff-months "
          "(smaller is better).")
    for label, bucket in zip(("Fixed effort per thousand lines", "Fitted size-only curve",
                              "Size plus project ratings"), errors):
        print(f"   {label:35} {mean(bucket):8.1f}  (median {median(bucket):.1f})")
    fixed, size_only, full = map(mean, errors)
    if full < min(fixed, size_only):
        print("   Yes. Using project ratings reduced the average miss against both "
              "size-only rules.")
    elif full < max(fixed, size_only):
        print("   Mixed. Using project ratings beat one size-only rule on average.")
    else:
        print("   No. Using project ratings failed to beat either size-only rule on average.")
    print("   Each estimate was made with that project's actual effort held out.")


def staffing_pairs(projects, context):
    eligible = [i for i, row in enumerate(projects)
                if all(row[name] is not None for name in (*STAFF, EFFORT, DEFECTS))]
    if not eligible:
        return []
    highest = tuple(max(projects[i][name] for i in eligible) for name in STAFF)
    top = [i for i in eligible if tuple(projects[i][name] for name in STAFF) == highest]
    alternatives = [i for i in eligible if i not in top]

    def distance(i, j):
        a, b = projects[i], projects[j]
        size_gap = abs(math.log(a[SIZE] / b[SIZE]))
        rating_gap = mean(abs(a[name] - b[name])
                          if a[name] is not None and b[name] is not None else 1
                          for name in context)
        return size_gap + rating_gap

    # Match the closest available pairs first without reusing a project.
    pairs = []
    used = set()
    for _, i, j in sorted((distance(i, j), i, j) for i in top for j in alternatives):
        if i not in used and j not in used:
            pairs.append((i, j))
            used.update((i, j))
    return pairs


def staffing_race(projects, drivers):
    print("\n2. Is the advice better than always staffing with top-rated people?")
    context = tuple(name for name in drivers if name not in STAFF)
    pairs = staffing_pairs(projects, context)
    if not pairs:
        print("   The data have no complete top-rated versus other-staffing pairs.")
        return

    baseline, advised = [], []
    for top, alternative in pairs:
        training = [row for i, row in enumerate(projects) if i not in (top, alternative)]
        models = [fit(training, drivers, outcome) for outcome in (EFFORT, DEFECTS)]
        original = projects[top]
        # Compare staffing at the same planned size and other project ratings.
        option = dict(original)
        option.update({name: projects[alternative][name] for name in STAFF})
        score = sum(math.log1p(predict(option)) - math.log1p(predict(original))
                    for predict in models)
        baseline.append(original)
        advised.append(projects[alternative] if score < 0 else original)

    print(f"   We compared {len(pairs)} historical pairs matched on code size and other ratings.")
    print("   In each pair, one project had the highest observed analyst and programmer")
    print("   capability ratings, and the other had a different staffing profile.")
    print("   The advice weighs proportional changes in effort and defects equally.")
    print("   Both projects in each pair were held out when fitting the advice.")
    print("   Historical averages           Staff-months      Defects")
    for label, rows in (("Always top-rated", baseline), ("Model advice", advised)):
        print(f"   {label:28} {mean(row[EFFORT] for row in rows):12.1f}"
              f" {mean(row[DEFECTS] for row in rows):12.1f}")
    switches = sum(a is not b for a, b in zip(baseline, advised))
    print(f"   The advice chose a different staffing profile in {switches} of "
          f"{len(pairs)} pairs.")
    effort_delta, defects_delta = (
        mean(a[outcome] - b[outcome] for a, b in zip(advised, baseline))
        for outcome in (EFFORT, DEFECTS)
    )
    if switches == 0:
        print("   The two policies tied in all matched pairs.")
    elif effort_delta * defects_delta < 0:
        print("   Mixed result. One outcome improved and the other worsened.")
    elif effort_delta < 0 or defects_delta < 0:
        print("   The advice improved the historical comparison.")
    elif effort_delta > 0 or defects_delta > 0:
        print("   The top-rated rule performed better in the historical comparison.")
    else:
        print("   Both policies had the same historical averages.")
    print("   The data cannot establish which staffing policy works better on a new")
    print("   project. Each recorded outcome came from a different project, which")
    print("   could differ in ways the project ratings do not capture.")


def main():
    projects, drivers = read_projects()
    effort_race(projects, drivers)
    staffing_race(projects, drivers)


if __name__ == "__main__":
    main()
