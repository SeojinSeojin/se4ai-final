"""Compare NASA93 effort forecasts and staffing rules on historical projects."""

from collections import Counter, defaultdict
from math import exp, log
from pathlib import Path
from statistics import mean, median

import ezr


def size_curve(rows, size, outcome):
    """Fit a power curve using projects with known size and outcome."""
    points = [(log(row[size]), log(row[outcome])) for row in rows
              if row[size] != "?" and row[outcome] != "?"]
    x_mean = mean(x for x, _ in points)
    y_mean = mean(y for _, y in points)
    variance = sum((x - x_mean) ** 2 for x, _ in points)
    slope = (sum((x - x_mean) * (y - y_mean) for x, y in points)
             / variance if variance else 0)

    def predict(row):
        return y_mean if row[size] == "?" else y_mean + slope * (log(row[size]) - x_mean)

    return predict


def nearest_adjustment(row, examples, columns, count):
    """Average the log residuals of the closest historical analogues."""
    neighbors = sorted(
        examples,
        key=lambda example: ezr.dist(
            (ezr.gap(col, row[col.at], example[0][col.at]) for col in columns),
            len(columns),
        ),
    )[:count]
    return tuple(map(mean, zip(*(residuals for _, residuals in neighbors))))


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    size, effort, defects, acap, pcap = map(
        source.names.index, ("Kloc+", "Effort-", "Defects-", "acap", "pcap")
    )
    outcomes = effort, defects
    highest = ("vh", "vh")
    size_errors, project_errors = [], []
    staffing_changes = []
    observed_matches = Counter()
    different_choices = 0

    for index, project in enumerate(source.rows):
        train = ezr.clone(source, source.rows[:index] + source.rows[index + 1:])
        curves = [size_curve(train.rows, size, outcome) for outcome in outcomes]
        forecast_columns = [train.cols[size], *train.x]
        context_columns = [col for col in forecast_columns if col.at not in (acap, pcap)]
        effort_examples = [
            (row, (log(row[effort]) - curves[0](row),))
            for row in train.rows if row[effort] != "?"
        ]
        if project[size] != "?" and project[effort] != "?":
            size_only = curves[0](project)
            adjustment, = nearest_adjustment(project, effort_examples, forecast_columns, 5)
            size_errors.append(abs(project[effort] - exp(size_only)))
            project_errors.append(abs(project[effort] - exp(size_only + adjustment)))

        profiles = defaultdict(list)
        for row in train.rows:
            profile = row[acap], row[pcap]
            if "?" in (*profile, row[size], *(row[outcome] for outcome in outcomes)):
                continue
            profiles[profile].append((
                row, tuple(log(row[outcome]) - curve(row)
                           for outcome, curve in zip(outcomes, curves))
            ))
        if len(profiles[highest]) < 3 or project[size] == "?":
            continue
        estimates = {
            profile: nearest_adjustment(project, examples, context_columns, 3)
            for profile, examples in profiles.items() if len(examples) >= 3
        }
        # Equal weight for proportional changes in effort and defects.
        choice = min(estimates, key=lambda profile: (sum(estimates[profile]), profile))
        different_choices += choice != highest
        staffing_changes.append(tuple(a - b for a, b in zip(estimates[choice], estimates[highest])))
        actual = project[acap], project[pcap]
        observed_matches["highest"] += actual == highest
        observed_matches["advice"] += actual == choice

    baseline, model = mean(size_errors), mean(project_errors)
    verdict = ("Yes" if model < baseline else "No" if model > baseline else "They tied")
    print(f"Does the effort estimate beat code size alone? {verdict}.")
    print(f"  Average absolute budget error across {len(size_errors)} projects")
    print(f"    Code size alone (fitted power curve)       {baseline:,.1f} staff-months")
    print(f"    Code size plus project and team ratings   {model:,.1f} staff-months")
    print(f"  Each project was forecast using only the other projects. "
          f"Median errors were {median(size_errors):,.1f} and {median(project_errors):,.1f} staff-months.")

    print("\nIs the staffing advice better than always assigning top-rated people?")
    print("  The historical records are too thin to establish that.")
    if staffing_changes:
        print(f"  The advice chose a different analyst/programmer capability combination "
              f"for {different_choices} of {len(staffing_changes)} projects.")
        print("  It used three similar historical projects per staffing option and gave equal")
        print("  weight to proportional changes in projected effort and defects.")
        effort_change, defects_change = (100 * (exp(mean(values)) - 1)
                                         for values in zip(*staffing_changes))
        print(f"  Projected change versus top ratings for both roles "
              f"was {effort_change:+.1f}% in effort and {defects_change:+.1f}% in defects "
              "(geometric averages).")
        print(f"  In the historical records, {observed_matches['highest']} projects actually "
              f"had top ratings in both roles, and {observed_matches['advice']} matched the advice.")
        print("  These projections compare historical analogues. Each project has outcomes")
        print("  for only the team it actually had, so savings from switching teams remain unverified.")


if __name__ == "__main__":
    main()
