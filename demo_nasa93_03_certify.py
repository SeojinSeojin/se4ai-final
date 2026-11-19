"""Compare NASA93 effort and defects at a common software size."""

from math import expm1, log
from pathlib import Path
from random import Random
from statistics import mean, median, quantiles

import ezr


def groups(table, rating, selected, comparison, outcome):
    """Return (log size, log outcome, raw outcome) for each rating group."""
    rating_at, size_at, outcome_at = (
        table.names.index(name) for name in (rating, "Kloc+", outcome)
    )
    by_rating = {level: [] for level in (selected, *comparison)}
    offset = 1 if outcome == "Defects-" else 0
    for row in table.rows:
        level, size, value = row[rating_at], row[size_at], row[outcome_at]
        if level in by_rating and size != "?" and value != "?" and size > 0:
            by_rating[level].append((log(size), log(value + offset), value))
    return by_rating[selected], [row for level in comparison for row in by_rating[level]]


def adjusted_difference(first, second):
    """Fit log outcome to log size and a rating indicator by least squares."""
    first_x, first_y, _ = map(mean, zip(*first))
    second_x, second_y, _ = map(mean, zip(*second))
    # Center within ratings to estimate a common size slope.
    centered = [
        (x - avg_x, y - avg_y)
        for group, avg_x, avg_y in ((first, first_x, first_y), (second, second_x, second_y))
        for x, y, _ in group
    ]
    slope = sum(x * y for x, y in centered) / sum(x * x for x, _ in centered)
    return first_y - second_y - slope * (first_x - second_x)


def report(table, question, rating, selected, comparison, outcome, units):
    first, second = groups(table, rating, selected[0], comparison[0], outcome)
    rng = Random(42)
    draws = [
        adjusted_difference(rng.choices(first, k=len(first)),
                            rng.choices(second, k=len(second)))
        for _ in range(5000)
    ]
    cutoffs = quantiles(draws, n=40, method="inclusive")
    low, high = cutoffs[0], cutoffs[-1]
    estimate = adjusted_difference(first, second)
    print(question)
    for label, group in ((selected[1], first), (comparison[1], second)):
        print(f"  {label}: {len(group)} projects, median "
              f"{median(row[2] for row in group):,.1f} {units}.")
    print(f"  At the same software size, the estimate is {expm1(estimate):+.0%} "
          f"(95% uncertainty interval {expm1(low):+.0%} to {expm1(high):+.0%}).")
    if low <= 0 <= high:
        print(f"  The data do not establish a difference in {units} after accounting for size.")
    else:
        direction = "more" if estimate > 0 else "fewer"
        print(f"  The data show an association with {direction} {units} after accounting for size.")
    print()


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    report(table, "Do projects with top-rated analysts need less effort?",
           "acap", ("vh", "Very high analyst capability"),
           (("h", "n"), "High or nominal analyst capability"), "Effort-", "staff-months")
    report(table, "Do compressed schedules come with more defects?",
           "sced", ("l", "Compressed schedule"), (("n",), "Nominal schedule"),
           "Defects-", "defects")
    print("The intervals resample projects within each rating group. The effort "
          "comparison pools the high and nominal analyst ratings. "
          "The defect model uses defects plus one so it can handle zero counts.")
    print("These historical comparisons account for software size only. "
          "They cannot show what would happen if you changed staffing or schedule "
          "on a new project.")


if __name__ == "__main__":
    main()
