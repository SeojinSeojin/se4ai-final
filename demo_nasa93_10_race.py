"""Compare effort forecasts and staffing policies on the NASA93 projects."""

from math import exp, log
from pathlib import Path
from statistics import linear_regression, mean, median

import ezr


DATA = Path(__file__).with_name("data") / "nasa93dem.csv"
NEIGHBORS = 5
TOP = ("vh", "vh")
HIGH = ("h", "h")


def size_curve(rows, size, outcome):
    """Fit a power law and return a predictor on the log scale."""
    fit = linear_regression(
        [log(row[size]) for row in rows],
        [log(row[outcome]) for row in rows],
    )

    def predict(row):
        return fit.intercept + fit.slope * log(row[size])

    return predict


def context_table(source, rows, excluded=()):
    table = ezr.clone(source, rows)
    table.x = [col for col in table.x if col.txt not in excluded]
    return table


def nearest(table, query, rows):
    return sorted(rows, key=lambda row: ezr.xdist(table, query, row))[:NEIGHBORS]


def effort_race(source, size, effort):
    rows = [row for row in source.rows if row[size] != "?" and row[effort] != "?"]
    # Use log size as an input even though the MOOT file marks size as a goal.
    errors = []
    for index, project in enumerate(rows):
        training = rows[:index] + rows[index + 1:]
        curve = size_curve(training, size, effort)
        table = context_table(source, training)
        table.x.append(ezr.adds((log(row[size]) for row in training), ezr.Num("LogSize", size)))

        def features(row):
            result = row.copy()
            result[size] = log(row[size])
            return result

        query = features(project)
        neighbors = sorted(
            training, key=lambda row: ezr.xdist(table, query, features(row))
        )[:NEIGHBORS]
        correction = median(log(row[effort]) - curve(row) for row in neighbors)
        baseline = exp(curve(project))
        adjusted = exp(curve(project) + correction)
        errors.append((abs(baseline - project[effort]), abs(adjusted - project[effort])))

    size_errors, adjusted_errors = zip(*errors)
    baseline_mae, adjusted_mae = mean(size_errors), mean(adjusted_errors)
    verdict = "Yes" if adjusted_mae < baseline_mae else "No"
    print(f"Does the estimate beat code size alone? {verdict}, by average error "
          f"across {len(rows)} held-out projects.")
    print(f"  Average absolute error: {baseline_mae:,.1f} staff-months for size alone "
          f"and {adjusted_mae:,.1f} with project ratings.")
    print(f"  The ratings-based estimate was closer on "
          f"{sum(new < old for old, new in errors)} of {len(rows)} projects.")


def staffing_race(source, size, effort, defects, analyst, programmer):
    def profile(row):
        return row[analyst], row[programmer]

    eligible = [
        row for row in source.rows
        if all(row[col] != "?" for col in (size, effort, defects))
    ]
    top = [row for row in eligible if profile(row) == TOP]
    high = [row for row in eligible if profile(row) == HIGH]
    if len(top) < 2 or len(high) < len(top):
        print("Is the staffing advice better? Too few projects to compare the two policies.")
        return

    # Pair projects using their planning inputs only, giving log size half the weight.
    context = context_table(source, eligible, ("acap", "pcap"))

    def matching_distance(pair):
        first, second = pair
        return ezr.dist((log(first[size] / second[size]),
                         ezr.xdist(context, first, second)), 2)

    candidates = sorted(
        ((first, second) for first in top for second in high), key=matching_distance
    )
    used = set()
    comparisons = []
    size_ratios = []
    for first, second in candidates:
        if id(first) in used or id(second) in used:
            continue
        used.update((id(first), id(second)))
        training = [row for row in eligible if row is not first and row is not second]
        table = context_table(source, training, ("acap", "pcap"))
        curves = [size_curve(training, size, outcome) for outcome in (effort, defects)]
        outcomes = (effort, defects)

        def residuals(row):
            return tuple(log(row[outcome]) - curve(row)
                         for outcome, curve in zip(outcomes, curves))

        def predict(group):
            neighbors = nearest(table, first, (row for row in training if profile(row) == group))
            return tuple(median(values) for values in zip(*(residuals(row) for row in neighbors)))

        top_prediction, high_prediction = predict(TOP), predict(HIGH)
        # Equal weight to proportional changes in effort and defects.
        choose_high = mean(high_prediction) < mean(top_prediction)
        change = tuple(high_value - top_value for high_value, top_value
                       in zip(residuals(second), residuals(first)))
        comparisons.append((choose_high, change if choose_high else (0.0, 0.0)))
        size_ratios.append(max(first[size], second[size]) / min(first[size], second[size]))

    chosen = sum(choose_high for choose_high, _ in comparisons)
    effort_change, defects_change = (mean(values) for values in
                                    zip(*(change for _, change in comparisons)))
    combined_change = mean((effort_change, defects_change))
    if combined_change < 0:
        verdict = "Yes, in this historical comparison."
    elif combined_change > 0:
        verdict = "No, in this historical comparison."
    else:
        verdict = "The two policies tied in this historical comparison."
    print(f"Is the staffing advice better than always using top-rated people? "
          f"{verdict}")
    print(f"  Top-rated means very high analyst and programmer capability. The advice "
          f"chose high capability in both roles for {chosen} of {len(comparisons)} matched cases.")
    print(f"  Compared with always choosing very high, the advice had "
          f"{exp(effort_change) - 1:+.1%} effort and {exp(defects_change) - 1:+.1%} defects "
          f"after size adjustment.")
    print("  The comparison gives equal weight to proportional changes in staff-months "
          "and defects.")
    print(f"  Evidence comes from {len(comparisons)} historical pairs, each held out "
          f"when making its recommendation. Paired sizes differed by up to "
          f"{max(size_ratios):.2f}×. Treat this as an association between staffing "
          "and outcomes in these projects.")


def main():
    source = ezr.Tbl(ezr.csv(str(DATA)))
    size, effort, defects, analyst, programmer = (
        source.names.index(name) for name in ("Kloc+", "Effort-", "Defects-", "acap", "pcap")
    )
    effort_race(source, size, effort)
    print()
    staffing_race(source, size, effort, defects, analyst, programmer)


if __name__ == "__main__":
    main()
