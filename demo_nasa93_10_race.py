"""Backtest effort estimates and audit staffing advice against NASA93 projects."""

import csv
from math import exp, isfinite, log
from pathlib import Path
from statistics import fmean, linear_regression, median

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
STAFF = ("acap", "pcap")
LEVELS = ("vl", "l", "n", "h", "vh", "xh")


def load_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        context = tuple(
            name for name in reader.fieldnames
            if not name.endswith(("X", "+", "-")) and name not in STAFF
        )
        projects = []
        for raw in reader:
            project = {}
            for name, value in raw.items():
                if name.endswith("X"):
                    continue
                value = value.strip()
                project[name] = (
                    None if value in ("", "?")
                    else float(value) if name[0].isupper() else value
                )
            projects.append(project)
    return projects, context


def usable(project, column):
    value = project[column]
    if value is None or not isfinite(value):
        return False
    return value >= 0 if column == DEFECTS else value > 0


def context_gap(left, right, columns):
    # Missing ratings provide no evidence of a match.
    return fmean(
        left[name] is None or right[name] is None or left[name] != right[name]
        for name in columns
    )


def size_gap(left, right):
    return abs(log(left[SIZE] / right[SIZE]))


def fit_size(training, outcome):
    sizes = [log(row[SIZE]) for row in training]
    # log(1 + count) also accepts projects with zero recorded defects.
    offset = int(outcome == DEFECTS)
    values = [log(row[outcome] + offset) for row in training]
    if min(sizes) == max(sizes):
        return 0.0, median(values), offset
    slope, intercept = linear_regression(sizes, values)
    return slope, intercept, offset


def size_estimate(project, fit):
    slope, intercept, offset = fit
    return max(0.0, exp(intercept + slope * log(project[SIZE])) - offset)


def adjusted_outcome(peer, project, outcome, fit):
    slope, _, offset = fit
    return max(0.0, (peer[outcome] + offset) *
               (project[SIZE] / peer[SIZE]) ** slope - offset)


def peer_estimate(project, training, columns, outcome, fit):
    nearest = sorted(
        training,
        key=lambda peer: size_gap(project, peer) + 2 * context_gap(project, peer, columns),
    )[:5]
    return median(adjusted_outcome(peer, project, outcome, fit) for peer in nearest)


def effort_race(projects, columns):
    print("1. Does the effort estimate beat code size alone?")
    if len(projects) < 6:
        print("Too few projects with known size and effort for the five-peer comparison.")
        return
    size_errors, peer_errors = [], []
    for index, project in enumerate(projects):
        training = projects[:index] + projects[index + 1:]
        fit = fit_size(training, EFFORT)
        actual = project[EFFORT]
        size_errors.append(abs(size_estimate(project, fit) - actual))
        peer_errors.append(abs(peer_estimate(project, training, columns, EFFORT, fit) - actual))

    baseline, advice = fmean(size_errors), fmean(peer_errors)
    verdict = "Yes" if advice < baseline else "No"
    print(f"{verdict} on average across {len(projects)} historical projects. "
          f"The size-only estimate missed by {baseline:,.1f} staff-months on average. "
          f"The estimate using size and project ratings missed by {advice:,.1f}.")
    print("The size-only rule was fitted to historical code size and effort. "
          "The other estimate also used ratings to find five similar projects. "
          "Both left the project being estimated out of training.")
    print(f"The rating-based estimate was closer on "
          f"{sum(a < b for a, b in zip(peer_errors, size_errors))} of {len(projects)} projects. "
          f"The typical miss was {median(size_errors):,.1f} staff-months for size alone "
          f"and {median(peer_errors):,.1f} for size and ratings.")


def staffing(project):
    return tuple(project[name] for name in STAFF)


def staffing_race(projects, context):
    print("\n2. Is the staffing advice better than always using top-rated people?")
    if not projects:
        print("The archive has too few complete staffing records to compare.")
        return
    top = tuple(max((row[name] for row in projects), key=LEVELS.index) for name in STAFF)
    top_projects = [project for project in projects if staffing(project) == top]
    print(f"Top-rated means the highest recorded analyst and programmer capability "
          f"(archive ratings {top[0].upper()} and {top[1].upper()}). "
          f"{len(top_projects)} of {len(projects)} usable projects had both.")
    outcomes = (EFFORT, DEFECTS)
    results = []
    for project in top_projects:
        # Find one observed comparison per staffing profile using inputs alone.
        matches = {}
        for peer in sorted(projects, key=lambda row: size_gap(project, row) +
                           2 * context_gap(project, row, context)):
            gap = context_gap(project, peer, context)
            if staffing(peer) != top and size_gap(project, peer) <= log(2) and gap <= 0.25:
                matches.setdefault(staffing(peer), peer)
        options = [project, *matches.values()]
        held_out = {id(row) for row in options}
        training = [row for row in projects if id(row) not in held_out]
        if not matches or len(training) < 5:
            continue

        fits = {outcome: fit_size(training, outcome) for outcome in outcomes}
        forecasts = []
        for option in options:
            profile = dict(project, **dict(zip(STAFF, staffing(option))))
            forecasts.append(tuple(
                peer_estimate(profile, training, context + STAFF, outcome, fits[outcome])
                for outcome in outcomes
            ))
        # Require a forecast improvement in both goals before switching.
        top_forecast = forecasts[0]
        eligible = [
            i for i, forecast in enumerate(forecasts)
            if all(value < base for value, base in zip(forecast, top_forecast))
        ]
        chosen = min(eligible, key=lambda i: sum(
            value / base for value, base in zip(forecasts[i], top_forecast)
        ), default=0)
        actual = tuple(
            adjusted_outcome(options[chosen], project, outcome, fits[outcome])
            for outcome in outcomes
        )
        results.append((bool(chosen), actual, tuple(project[outcome] for outcome in outcomes)))

    print(f"Matched comparisons available for {len(results)} of {len(top_projects)} "
          "top-rated projects. An alternative had to be within a factor of two in code size "
          "and matching at least three quarters of the other ratings. "
          "The advice recommended a switch only when it forecast lower effort and fewer defects, "
          "using records outside the comparison.")
    switches = [(actual, baseline) for changed, actual, baseline in results if changed]
    if switches:
        wins = sum(all(a < b for a, b in zip(actual, baseline)) for actual, baseline in switches)
        print(f"The advice switched in {len(switches)} comparisons. "
              f"The matched alternative had lower size-adjusted effort and fewer defects "
              f"in {wins} of those. Across the switches, average effort was "
              f"{fmean(a[0] for a, _ in switches):,.1f} versus "
              f"{fmean(b[0] for _, b in switches):,.1f} staff-months, and average defects were "
              f"{fmean(a[1] for a, _ in switches):,.1f} versus "
              f"{fmean(b[1] for _, b in switches):,.1f}.")
    else:
        print("The advice produced no switches we could check against a matched project.")
    print("The archive does not establish that the advice beats always using top-rated people. "
          "These are comparisons between different projects. The archive records neither "
          "what would have happened with different staff on the same project nor "
          "the cost or availability of top-rated people.")


def main():
    projects, context = load_projects()
    effort_projects = [
        project for project in projects if usable(project, SIZE) and usable(project, EFFORT)
    ]
    staffing_projects = [
        project for project in effort_projects
        if usable(project, DEFECTS)
        and all(rating in LEVELS for rating in staffing(project))
    ]
    effort_race(effort_projects, context + STAFF)
    staffing_race(staffing_projects, context)


if __name__ == "__main__":
    main()
