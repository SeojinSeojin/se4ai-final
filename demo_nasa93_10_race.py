"""Compare effort estimates and staffing choices on historical NASA projects."""

from math import exp, log
from pathlib import Path
from statistics import linear_regression, mean

import ezr


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
STAFF = ("acap", "pcap", "pcon", "apex", "plex", "ltex")
LEVELS = ("vl", "l", "n", "h", "vh", "xh")
NEIGHBORS = 5


def fit(table, rows, size, outcomes):
    """Fit size curves and keep each training project's log residuals."""
    training = ezr.clone(table, rows)
    sizes = [log(row[size]) for row in rows]
    curves = [
        linear_regression(sizes, [log(row[at]) for row in rows])
        for at in outcomes
    ]

    def baseline(row):
        return [intercept + slope * log(row[size]) for slope, intercept in curves]

    residuals = [
        [log(row[at]) - predicted for at, predicted in zip(outcomes, baseline(row))]
        for row in rows
    ]

    def estimate(row):
        nearest = sorted(range(len(rows)), key=lambda i: ezr.xdist(training, row, rows[i]))
        return [
            predicted + mean(residuals[i][j] for i in nearest[:NEIGHBORS])
            for j, predicted in enumerate(baseline(row))
        ]

    return baseline, estimate


def effort_race(table, size, effort):
    errors = [[], []]
    for i, project in enumerate(table.rows):
        train = table.rows[:i] + table.rows[i + 1:]
        for scores, predict in zip(errors, fit(table, train, size, (effort,))):
            scores.append(abs(exp(predict(project)[0]) - project[effort]))

    baseline, model = map(mean, errors)
    wins = sum(new < old for old, new in zip(*errors))
    print("1. Does the estimate beat the code-size rule?")
    verdict = "Yes" if model < baseline else "No"
    print(f"{verdict} on mean absolute error across {len(table.rows)} held-out projects.")
    print(f"  Code size alone: {baseline:,.1f} staff-months off on average.")
    print(f"  Size and project ratings: {model:,.1f} staff-months off on average.")
    print(f"  The rating-based estimate was closer on {wins} of {len(table.rows)} projects.")
    print("  The size-only rule fits an effort curve to estimated thousands of lines of code.")
    print("  The second estimate adjusts that curve using five similar past projects.")
    print()


def staffing_race(table, size, effort, defects, staff):
    rows = table.rows
    top = [
        max((row[at] for row in rows if row[at] != "?"), key=LEVELS.index)
        for at in staff
    ]
    staffed = [row for row in rows if all(row[at] != "?" for at in staff)]
    full_top = sum(all(row[at] == level for at, level in zip(staff, top)) for row in staffed)
    print("2. Does the staffing advice beat always assigning top-rated people?")
    print(f"The full comparison is inconclusive. {full_top} of {len(rows)} projects")
    print("had the highest recorded rating on all six personnel and experience measures.")

    # Use observed analyst and programmer capability as a narrower comparison.
    top_capability = [
        row for row in staffed if all(row[at] == level for at, level in zip(staff[:2], top[:2]))
    ]
    available = [row for row in staffed if row not in top_capability]
    context = [col for col in table.x if col.at not in staff and col.at != size]
    outcomes = (effort, defects)
    switches = 0
    realized = [[], []]
    pairs = 0
    for project in top_capability:
        nearby = [
            row for row in available if abs(log(row[size] / project[size])) <= log(2)
        ]
        if not nearby:
            continue
        alternative = min(
            nearby,
            key=lambda row: ezr.dist(
                [ezr.gap(col, row[col.at], project[col.at]) for col in context]
                + [abs(log(row[size] / project[size])) / log(2)],
                len(context) + 1,
            ),
        )
        available.remove(alternative)
        pairs += 1
        train = [row for row in rows if row is not project and row is not alternative]
        baseline, estimate = fit(table, train, size, outcomes)

        # Compare the two observed staffing profiles on the same project brief.
        proposed = project.copy()
        for at in staff:
            proposed[at] = alternative[at]
        keep = estimate(project)
        change = estimate(proposed)
        # Switch only if the model predicts an improvement on both objectives.
        if all(new < old for old, new in zip(keep, change)):
            switches += 1
            for j, at in enumerate(outcomes):
                old = log(project[at]) - baseline(project)[j]
                new = log(alternative[at]) - baseline(alternative)[j]
                realized[j].append(new - old)
        else:
            for changes in realized:
                changes.append(0)

    print(f"  Historical proxy: matched {pairs} of {len(top_capability)} projects with")
    print("  top-rated analysts and programmers to distinct projects within a factor of")
    print("  two in size, favoring similar non-staff ratings and closer sizes.")
    print(f"  The advice picked the alternative in {switches} of {pairs} held-out comparisons.")
    if pairs:
        for label, changes in zip(("staff-months", "defects"), realized):
            change = 100 * (exp(mean(changes)) - 1)
            print(f"  Size-adjusted change versus the top-capability rule: {change:+.1f}% {label}.")
        print("  These percentages average the proportional changes across all pairs on a log scale.")
    print("  These were different projects with observational outcomes. The proxy")
    print("  cannot establish what changing staff would do on the same project.")


def main():
    source = iter(ezr.csv(str(DATA)))
    names = next(source)
    size, effort, defects = (names.index(name) for name in ("Kloc+", "Effort-", "Defects-"))
    staff = tuple(names.index(name) for name in STAFF)

    # Use size as an input for these comparisons because scope is given.
    headers = names.copy()
    headers[size] = "Kloc"
    rows = [row for row in source if all(row[at] != "?" and row[at] > 0
                                        for at in (size, effort, defects))]
    table = ezr.Tbl([headers, *rows])
    effort_race(table, size, effort)
    staffing_race(table, size, effort, defects, staff)


if __name__ == "__main__":
    main()
