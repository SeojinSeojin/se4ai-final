"""Compare analyst capability and schedule pressure in NASA93DEM."""

from math import exp, log
from pathlib import Path
from random import Random
from statistics import mean, median, quantiles

import ezr


def project_groups(table, rating, outcome, focal, comparison):
    rating_at, size_at, outcome_at = (
        table.names.index(name) for name in (rating, "Kloc+", outcome)
    )
    groups = {level: [] for level in (focal, *comparison)}
    for row in table.rows:
        level, size, result = row[rating_at], row[size_at], row[outcome_at]
        if level in groups and size != "?" and result != "?":
            groups[level].append((log(size), log(result)))
    return groups[focal], [project for level in comparison for project in groups[level]]


def adjusted_difference(focal, comparison):
    """Fit log outcome on log size and a group indicator."""
    cross_product = size_variation = 0.0
    centers = []
    for group in (focal, comparison):
        sizes, outcomes = zip(*group)
        size_mean, outcome_mean = mean(sizes), mean(outcomes)
        centers.append((size_mean, outcome_mean))
        for size, outcome in group:
            cross_product += (size - size_mean) * (outcome - outcome_mean)
            size_variation += (size - size_mean) ** 2
    slope = cross_product / size_variation
    (size_a, outcome_a), (size_b, outcome_b) = centers
    return (outcome_a - outcome_b) - slope * (size_a - size_b)


def compare(focal, comparison, rng):
    estimate = adjusted_difference(focal, comparison)
    # Resample projects within each rating group, preserving the group sizes.
    draws = [
        adjusted_difference(
            rng.choices(focal, k=len(focal)),
            rng.choices(comparison, k=len(comparison)),
        )
        for _ in range(10_000)
    ]
    percentiles = quantiles(draws, n=40)
    return tuple(100 * (exp(value) - 1)
                 for value in (estimate, percentiles[0], percentiles[-1]))


def report(table, rng, *, question, rating, outcome, focal, comparison,
           groups_label, units, expected_direction, expected):
    first, second = project_groups(table, rating, outcome, focal, comparison)
    estimate, low, high = compare(first, second, rng)
    print(question)
    print(f"  {groups_label} ({len(first)} vs {len(second)} projects).")
    medians = [median(exp(result) for _, result in group) for group in (first, second)]
    print(f"  Observed medians were {medians[0]:,.1f} vs {medians[1]:,.1f} {units}.")
    direction = "lower" if estimate < 0 else "higher"
    print(f"  At the same software size, the model estimates {abs(estimate):.1f}% "
          f"{direction} {'effort' if outcome == 'Effort-' else 'defect counts'}.")
    print(f"  The 95% bootstrap interval for the change was {low:+.1f}% to {high:+.1f}%.")
    if low <= 0 <= high:
        print(f"  The data are inconclusive about whether {expected}.")
    elif direction == expected_direction:
        print(f"  The data support an association in the expected direction.")
    else:
        print("  The data point in the opposite direction from the question.")
    print()


def main():
    data = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(data)))
    rng = Random(93)
    report(
        table, rng,
        question="Do projects with top-rated analysts need less effort?",
        rating="acap", outcome="Effort-", focal="vh", comparison=("h", "n"),
        groups_label="Very high analyst capability vs high or nominal",
        units="staff-months", expected_direction="lower",
        expected="top-rated analysts are associated with lower effort",
    )
    report(
        table, rng,
        question="Do projects with squeezed schedules have more defects?",
        rating="sced", outcome="Defects-", focal="l", comparison=("n",),
        groups_label="Compressed schedule rating (low) vs nominal",
        units="defects", expected_direction="higher",
        expected="schedule compression is associated with more defects",
    )
    print("These comparisons account for software size. Other project differences")
    print("could explain the results, so neither comparison establishes cause and effect.")


if __name__ == "__main__":
    main()
