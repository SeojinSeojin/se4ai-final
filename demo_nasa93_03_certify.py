"""Compare effort and defect outcomes in NASA93 after accounting for code size."""

import csv
from math import exp, log, sqrt
from pathlib import Path
from statistics import NormalDist, mean, median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
COMPARISONS = (
    ("Do projects with top-rated analysts take less effort?",
     "acap", {"vh": 1, "h": 0, "n": 0}, "Effort-",
     "very-high-rated analysts", "high or nominal-rated analysts", "staff-months", -1),
    ("Do projects on compressed schedules have more defects?",
     "sced", {"l": 1, "n": 0}, "Defects-",
     "compressed schedules", "nominal schedules", "defects", 1),
)


def read_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            project = {}
            for name, value in row.items():
                if name.endswith("X"):
                    continue
                value = value.strip()
                project[name] = (None if value == "?" else
                                 float(value) if name[0].isupper() else value)
            yield project


def remove_size(values, centered_size, size_sum_squares):
    """Return residuals after fitting an intercept and log code size."""
    average = mean(values)
    slope = sum(x * y for x, y in zip(centered_size, values)) / size_sum_squares
    return [y - average - slope * x for x, y in zip(centered_size, values)]


def adjusted_difference(samples):
    """Fit log(outcome) on log(size) and group, with HC3 robust uncertainty."""
    groups, sizes, outcomes = zip(*samples)
    log_sizes = [log(size) for size in sizes]
    average_size = mean(log_sizes)
    centered_size = [size - average_size for size in log_sizes]
    size_sum_squares = sum(size ** 2 for size in centered_size)
    group_residuals = remove_size(groups, centered_size, size_sum_squares)
    outcome_residuals = remove_size([log(y) for y in outcomes],
                                    centered_size, size_sum_squares)

    # Partial out log size from both the outcome and the group indicator.
    group_sum_squares = sum(x ** 2 for x in group_residuals)
    gap = sum(x * y for x, y in zip(group_residuals, outcome_residuals))
    gap /= group_sum_squares

    variance_sum = 0.0
    for size, group, outcome in zip(centered_size, group_residuals, outcome_residuals):
        residual = outcome - gap * group
        leverage = (1 / len(samples) + size ** 2 / size_sum_squares
                    + group ** 2 / group_sum_squares)
        variance_sum += (group * residual / (1 - leverage)) ** 2
    standard_error = sqrt(variance_sum) / group_sum_squares

    # Bonferroni adjustment for two two-sided comparisons.
    critical = NormalDist().inv_cdf(1 - 0.05 / (2 * len(COMPARISONS)))
    margin = critical * standard_error
    return tuple(100 * (exp(value) - 1) for value in (gap, gap - margin, gap + margin))


def report(projects, question, driver, ratings, outcome, exposed, reference, unit,
           expected_direction):
    print(question)
    samples = [(ratings[row[driver]], row[SIZE], row[outcome]) for row in projects
               if row[driver] in ratings and row[SIZE] is not None
               and row[outcome] is not None]
    for group, label in ((1, exposed), (0, reference)):
        values = [value for flag, _, value in samples if flag == group]
        print(f"  {len(values)} projects with {label}, median {median(values):,.1f} {unit}.")
    if len(samples) < len(projects):
        print(f"  {len(projects) - len(samples)} projects lacked a usable rating, size, or outcome.")

    gap, low, high = adjusted_difference(samples)
    direction = "lower" if gap < 0 else "higher"
    if low <= 0 <= high:
        print("  Answer — No clear difference after accounting for code size.")
    elif gap * expected_direction > 0:
        print(f"  Answer — Yes, the size-adjusted {unit} were {direction} in this dataset.")
    else:
        print(f"  Answer — The size-adjusted {unit} were {direction}, the opposite of the claim.")
    print(f"  At the same code size, the estimated difference was {abs(gap):.1f}% {direction}")
    print(f"  for projects with {exposed} (uncertainty range {low:+.1f}% to {high:+.1f}%).")


def main():
    projects = list(read_projects())
    print(f"NASA93 software projects ({len(projects)} records)\n")
    for comparison in COMPARISONS:
        report(projects, *comparison)
        print()
    print("The ranges use log-scale regression and an approximate 95% confidence")
    print("level across both questions. These historical comparisons account for code")
    print("size. Other project differences may explain some or all of the gaps.")


if __name__ == "__main__":
    main()
