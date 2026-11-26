"""Compare analyst ratings and schedule pressure in the NASA93 MOOT data."""

import csv
import math
from pathlib import Path
from random import Random
from statistics import fmean, median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
RESAMPLES = 10_000


def read_projects():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            project = {}
            for header, raw in row.items():
                if header.endswith("X"):
                    continue
                value = raw.strip()
                if value in ("?", ""):
                    project[header] = None
                elif header[0].isupper():
                    project[header] = float(value)
                else:
                    project[header] = value
            yield project


def size_adjusted_gap(first, second):
    """Fit log(outcome) on log(size) and group, with a common size slope."""
    # Estimate the size slope from variation within each group.
    means = [(fmean(x for x, _ in group), fmean(y for _, y in group))
             for group in (first, second)]
    centered = [(x - mean_x, y - mean_y)
                for group, (mean_x, mean_y) in zip((first, second), means)
                for x, y in group]
    size_spread = sum(x * x for x, _ in centered)
    if not size_spread:
        return None
    slope = sum(x * y for x, y in centered) / size_spread
    (first_x, first_y), (second_x, second_y) = means
    return first_y - second_y - slope * (first_x - second_x)


def report(projects, question, rating, outcome, labels, first_ratings,
           second_ratings, unit, lower_expected):
    print(question)
    groups = [[], []]
    for project in projects:
        size, value = project["Kloc+"], project[outcome]
        if size is None or value is None or size <= 0 or value <= 0:
            continue
        for group, ratings in zip(groups, (first_ratings, second_ratings)):
            if project[rating] in ratings:
                group.append((size, value))

    for label, group in zip(labels, groups):
        if group:
            middle = median(value for _, value in group)
            print(f"  {label} ({len(group)} projects) had a median of {middle:,.1f} {unit}.")

    first, second = [[(math.log(x), math.log(y)) for x, y in group] for group in groups]
    if min(len(first), len(second)) < 2 or (gap := size_adjusted_gap(first, second)) is None:
        print("  Too little data to estimate a difference at the same code size.\n")
        return

    rng = Random(93)
    estimates = []
    for _ in range(RESAMPLES):
        estimate = size_adjusted_gap(rng.choices(first, k=len(first)),
                                     rng.choices(second, k=len(second)))
        if estimate is not None:
            estimates.append(estimate)

    percentiles = quantiles(estimates, n=40, method="inclusive")
    low, high = percentiles[0], percentiles[-1]
    change, low_pct, high_pct = (100 * math.expm1(value) for value in (gap, low, high))
    direction = "lower" if change < 0 else "higher"
    print(f"  At the same code size, the first group's fitted {unit} were "
          f"{abs(change):.1f}% {direction}.")
    print(f"  The 95% confidence interval runs from {low_pct:+.1f}% to {high_pct:+.1f}%.")
    if low <= 0 <= high:
        print("  The data are inconclusive. The range includes no difference.")
    elif (high < 0) == lower_expected:
        print("  The data support the proposed association.")
    else:
        print("  The data show an association in the opposite direction.")
    print()


def main():
    projects = list(read_projects())
    print(f"NASA93 project comparisons ({len(projects)} records)\n")
    report(projects, "Do projects with top-rated analysts take less effort?",
           "acap", "Effort-", ("Very high analyst rating", "High or nominal analyst rating"),
           {"vh"}, {"h", "n"}, "staff-months", lower_expected=True)
    report(projects, "Do compressed schedules come with more defects?",
           "sced", "Defects-", ("Compressed schedule (low rating)", "Nominal schedule"),
           {"l"}, {"n"}, "defects", lower_expected=False)
    print("The confidence ranges come from resampling projects within each rating group "
          "and refitting the code-size comparison. Each comparison uses projects with "
          "known ratings, positive code size, and positive outcomes.")
    print("Differences in project complexity or staffing can still influence these "
          "associations. The CSV gives defect counts without identifying which defects "
          "were found after release.")


if __name__ == "__main__":
    main()
