"""Compare an effort estimate and a staffing rule on historical NASA projects."""

import csv
from math import exp, log, log1p
from pathlib import Path
from statistics import mean, median

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
STAFF = ("acap", "pcap", "pcon", "apex", "plex", "ltex")
RATINGS = ("vl", "l", "n", "h", "vh", "xh")


def load_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = [name.strip() for name in reader.fieldnames]
        projects = []
        for raw in reader:
            row = {}
            for name, value in raw.items():
                name, value = name.strip(), value.strip()
                if not name.endswith("X"):
                    row[name] = (None if value in ("", "?") else
                                 float(value) if name[0].isupper() else value)
            if row[SIZE] is not None and row[SIZE] > 0:
                projects.append(row)
    drivers = [name for name in columns if not name.endswith(("X", "+", "-"))]
    return projects, drivers


def fit_size_curve(train, target):
    """Fit a power curve to size and outcome + 1, allowing zero defects."""
    xs = [log(row[SIZE]) for row in train]
    ys = [log1p(row[target]) for row in train]
    x_mean, y_mean = mean(xs), mean(ys)
    variance = sum((x - x_mean) ** 2 for x in xs)
    slope = (sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
             / variance if variance else 0.0)
    return lambda row: y_mean + slope * (log(row[SIZE]) - x_mean)


def distance(left, right, drivers):
    # All driver fields in this data are symbolic. Skip unavailable comparisons.
    mismatches = [left[name] != right[name] for name in drivers
                  if left[name] is not None and right[name] is not None]
    size_gap = abs(log(left[SIZE] / right[SIZE]))
    return size_gap + (mean(mismatches) if mismatches else 0.0)


def fit_estimators(train, target, drivers):
    size_curve = fit_size_curve(train, target)
    residuals = [log1p(row[target]) - size_curve(row) for row in train]

    def adjusted_log(row):
        peers = sorted(range(len(train)), key=lambda i: distance(row, train[i], drivers))
        return size_curve(row) + median(residuals[i] for i in peers[:5])

    return size_curve, adjusted_log


def effort_race(projects, drivers):
    rows = [row for row in projects if row[EFFORT] is not None]
    size_errors, adjusted_errors = [], []
    for i, project in enumerate(rows):
        size_only, adjusted = fit_estimators(rows[:i] + rows[i + 1:], EFFORT, drivers)
        for estimate, errors in ((size_only, size_errors), (adjusted, adjusted_errors)):
            prediction = max(0, exp(estimate(project)) - 1)
            errors.append(abs(prediction - project[EFFORT]))

    baseline, challenger = mean(size_errors), mean(adjusted_errors)
    verdict = ("Yes, by a small margin" if challenger < baseline else "No" if challenger > baseline
               else "They tied")
    print("1. Does the estimate beat code size alone?")
    print(f"{verdict} on average absolute error across {len(rows)} historical projects.")
    print("Each project was estimated using only the other projects. Both estimates use")
    print("a fitted size curve. The second also adjusts for errors on five similar projects")
    print("using size and ratings such as reliability, complexity, and team capability.")
    print(f"  Size alone             {baseline:8.1f} average absolute staff-month error")
    print(f"  Size and ratings       {challenger:8.1f} average absolute staff-month error")
    print(f"  Typical miss (median)  {median(size_errors):8.1f} vs."
          f" {median(adjusted_errors):.1f} staff-months")
    print(f"  Closer with ratings in {sum(a < b for a, b in zip(adjusted_errors, size_errors))}"
          f" of {len(rows)} projects.")


def staffing_race(projects, drivers):
    rows = [row for row in projects if all(row[name] is not None for name in (EFFORT, DEFECTS))]
    capabilities = ("acap", "pcap")
    top_ratings = tuple(max((row[name] for row in rows if row[name] in RATINGS),
                            key=RATINGS.index) for name in capabilities)
    top = [i for i, row in enumerate(rows)
           if tuple(row[name] for name in capabilities) == top_ratings]
    alternatives = [i for i, row in enumerate(rows) if i not in top
                    and all(row[name] is not None for name in STAFF)]
    context = [name for name in drivers if name not in STAFF]
    wins = losses = mixed = switches = matches = 0
    alternatives_better = 0
    print("\n2. Is the staffing advice better than always using the top-rated people?")
    print(f"Top-rated means the highest recorded analyst and programmer capability"
          f" ratings ({'/'.join(top_ratings)}).")
    print(f"Only {len(top)} of {len(rows)} projects used both top ratings.")
    print("For each, look for a distinct alternative with the same reliability and")
    print("complexity ratings and within a factor of two in size. Pick the closest")
    print("match by size and nonstaff ratings before looking at outcomes.")

    for i in top:
        reference = rows[i]
        eligible = [j for j in alternatives
                    if 0.5 <= rows[j][SIZE] / reference[SIZE] <= 2
                    and all(reference[name] is not None and rows[j][name] == reference[name]
                            for name in ("rely", "cplx"))]
        if not eligible:
            continue
        j = min(eligible, key=lambda j: distance(reference, rows[j], context))
        alternatives.remove(j)
        matches += 1
        alternative = rows[j]
        train = [row for k, row in enumerate(rows) if k not in (i, j)]
        proposed = {**reference, **{name: alternative[name] for name in STAFF}}
        predicted_changes, observed_changes = [], []
        for target in (EFFORT, DEFECTS):
            size_curve, estimate = fit_estimators(train, target, drivers)
            predicted_changes.append(estimate(proposed) - estimate(reference))
            observed_changes.append(log1p(alternative[target]) - size_curve(alternative)
                                    - log1p(reference[target]) + size_curve(reference))
        better_on_both = all(change < 0 for change in observed_changes)
        alternatives_better += better_on_both
        if all(change < 0 for change in predicted_changes):
            switches += 1
            if better_on_both:
                wins += 1
            elif all(change > 0 for change in observed_changes):
                losses += 1
            else:
                mixed += 1

    print("Recommend a switch only when the model forecasts both less effort and fewer")
    print("defects at the same size and project ratings. Fit the model without either")
    print("project in the pair and adjust the recorded outcomes for size.")
    print(f"  Matched comparisons: {matches}. Recommended switches: {switches}.")
    print(f"  After adjusting for size, {alternatives_better} of {matches} alternatives"
          " had both lower effort and fewer defects.")
    if switches:
        print(f"  Switch outcomes: {wins} better on both measures, {losses} worse on both,"
              f" {mixed} mixed or tied.")
    elif matches:
        print("  Both rules made the same choice in every matched comparison.")
    print("There are too few comparable projects to conclude the advice beats the")
    print("top-rated staffing rule. These are different historical projects, so other")
    print("project differences could explain the recorded outcomes.")


def main():
    projects, drivers = load_projects()
    effort_race(projects, drivers)
    staffing_race(projects, drivers)


if __name__ == "__main__":
    main()
